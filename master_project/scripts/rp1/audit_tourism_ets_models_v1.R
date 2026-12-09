a <- commandArgs(TRUE);root<-normalizePath(a[1]);out<-file.path(root,"reports/rp1_tourism_ets_utility_20261119_v1")
stopifnot(file.exists(file.path(out,"completed.json")))
jobs<-list.dirs(out,recursive=FALSE,full.names=TRUE);jobs<-jobs[grepl("/S[12]_",jobs)]
checks<-0L
for(job in jobs){
 request<-jsonlite::read_json(file.path(job,"request.json"),simplifyVector=FALSE)
 for(row in request$series){
  model<-readRDS(file.path(job,row$id,"evaluation_model.rds"))
  if(request$stage=="S1"){
   source<-readRDS(file.path(root,request$baseline,"series",row$id,"model.rds"))
   stopifnot(identical(as.numeric(model$x),as.numeric(unlist(row$values))))
  }else{
   source<-readRDS(file.path(job,row$id,"trained_model.rds"))
   stopifnot(identical(as.numeric(source$x),as.numeric(unlist(row$values))),
             identical(as.numeric(model$x),as.numeric(unlist(row$clean))))
  }
  stopifnot(identical(model$par,source$par),identical(model$components,source$components),identical(model$initstate,source$initstate))
  checks<-checks+4L
 }
}
jsonlite::write_json(list(status="PASS",checks=checks,workloads=length(jobs),new_fits=0,new_predictions=0),file.path(out,"model_semantics_verification.json"),auto_unbox=TRUE,pretty=TRUE)
