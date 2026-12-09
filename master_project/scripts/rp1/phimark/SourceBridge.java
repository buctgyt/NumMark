package PhiMark;

import com.alibaba.fastjson.JSON;
import com.alibaba.fastjson.JSONArray;
import com.alibaba.fastjson.JSONObject;
import io.jenetics.Genotype;
import io.jenetics.IntegerChromosome;
import io.jenetics.IntegerGene;
import io.jenetics.engine.Engine;
import io.jenetics.engine.EvolutionResult;
import io.jenetics.engine.Limits;
import io.jenetics.util.Factory;
import io.jenetics.util.RandomRegistry;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Random;
import java.util.Vector;

/** Local bridge. Native watermark/Data/Util/genetics sources remain unchanged. */
public final class SourceBridge {
    private static Data data(JSONArray columns) throws Exception {
        Data d = new Data(columns.size(), 0);
        for (int j=0; j<columns.size(); j++)
            for (Object v: columns.getJSONArray(j)) d.d.get(j).add((String)v);
        d.getLen();
        return d;
    }

    private static Vector<Integer> parameters(JSONArray input) {
        Vector<Integer> out = new Vector<>();
        for (int i=0; i<input.size(); i++) {
            out.add(input.getJSONArray(i).getInteger(0));
            out.add(input.getJSONArray(i).getInteger(1));
        }
        return out;
    }

    /* Original genetics.java objective, ranges, defaults and stopping rule.
       Differences: seeded RandomRegistry; serial executor; independent columns
       instead of mutating Data lists (which leaves names/len indices stale). */
    private static JSONObject select(int distinct, int length, long seed) {
        return RandomRegistry.with(new Random(seed), random -> {
            Factory<Genotype<IntegerGene>> factory = Genotype.of(
                IntegerChromosome.of(1,1000), IntegerChromosome.of(1,100));
            java.util.function.Function<Genotype<IntegerGene>,Double> fitness = gt ->
                Math.abs(distinct - gt.getChromosome(0).getGene().intValue()
                    * gt.getChromosome(1).getGene().intValue() * length * Math.log(2));
            Engine<IntegerGene,Double> engine = Engine.builder(fitness,factory)
                .minimizing().executor(Runnable::run).build();
            long[] generations = {0};
            Genotype<IntegerGene> best = engine.stream()
                .limit(Limits.byFitnessThreshold(distinct*0.025)).limit(100000)
                .peek(r -> generations[0]++)
                .collect(EvolutionResult.toBestGenotype());
            JSONObject out = new JSONObject(true);
            out.put("m",best.getChromosome(0).getGene().intValue());
            out.put("e",best.getChromosome(1).getGene().intValue());
            out.put("objective",fitness.apply(best));
            out.put("threshold",distinct*0.025);
            out.put("eligible",fitness.apply(best)<=distinct*0.025);
            out.put("generations",generations[0]);out.put("seed",seed);
            return out;
        });
    }

    public static void main(String[] args) throws Exception {
        JSONObject in = JSON.parseObject(new String(Files.readAllBytes(Paths.get(args[0])),StandardCharsets.UTF_8));
        JSONObject out = new JSONObject(true);
        String op = in.getString("operation");
        if (op.equals("select")) {
            JSONArray counts=in.getJSONArray("distinct_counts"); JSONArray selected=new JSONArray();
            for(int i=0;i<counts.size();i++) selected.add(select(counts.getIntValue(i),in.getIntValue("length"),in.getLongValue("seed")+i));
            out.put("selected",selected);
        } else if(op.equals("hash")) {
            JSONArray hashes=new JSONArray();
            for(Object s:in.getJSONArray("values")) hashes.add(Util.getMd5Result((String)s).toString());
            out.put("hashes",hashes);
        } else {
            Data d=data(in.getJSONArray("columns"));
            Vector<Integer> p=parameters(in.getJSONArray("parameters"));
            watermark wm=new watermark();
            String k1=in.getString("key1"), k2=in.getString("key2");
            if(op.equals("register")) {
                Vector<Vector<Vector<Integer>>> groups=wm.getAllPartitions(p,d,k1);
                Vector<StringBuffer> codes=wm.getAllVeri(wm.computeMasks(p),groups,k2,d,in.getString("message"));
                JSONArray c=new JSONArray();for(StringBuffer b:codes)c.add(b.toString());
                out.put("codes",c);out.put("groups",groups);
            } else if(op.equals("extract")) {
                Vector<StringBuffer> codes=new Vector<>();
                for(Object c:in.getJSONArray("codes"))codes.add(new StringBuffer((String)c));
                out.put("bits",wm.decodeWatermark(d,k1,k2,p,codes,in.getIntValue("length")));
            } else throw new IllegalArgumentException("Unknown operation");
        }
        System.out.println(JSON.toJSONString(out));
    }
}
