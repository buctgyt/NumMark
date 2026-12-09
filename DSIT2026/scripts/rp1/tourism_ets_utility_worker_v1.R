a <- commandArgs(TRUE); root <- normalizePath(a[1]); request <- jsonlite::read_json(a[2],simplifyVector=FALSE)
source(file.path(root,"scripts/rp1/tourism_ets_utility_adapter_v1.R"))
stopifnot(as.character(packageVersion("forecast"))=="8.12")
output <- request$output; dir.create(output,recursive=TRUE,showWarnings=FALSE)
for(row in request$series) {
 p <- file.path(output,row$id);dir.create(p,showWarnings=FALSE)
 stopifnot(!file.exists(file.path(p,"started")))
 writeLines(as.character(Sys.time()),file.path(p,"started"))
 result <- tryCatch({
  marked <- ts(unlist(row$values),start=unlist(row$start),frequency=12)
  clean <- ts(unlist(row$clean),start=unlist(row$start),frequency=12)
  t <- proc.time()[3]
  if(request$stage=="S1") {
   model <- readRDS(file.path(root,request$baseline,"series",row$id,"model.rds"))
   answer <- ets_input_use(marked,model)
  } else {stopifnot(request$stage=="S2");answer <- ets_training_use(marked,clean)}
  saveRDS(answer$model,file.path(p,"evaluation_model.rds"))
  if(!is.null(answer$fitted_model))saveRDS(answer$fitted_model,file.path(p,"trained_model.rds"))
  list(id=row$id,status="completed",prediction=answer$prediction,seconds=proc.time()[3]-t)
 },error=function(e)list(id=row$id,status="error",error=conditionMessage(e)))
 jsonlite::write_json(result,file.path(p,"result.json"),auto_unbox=TRUE,pretty=TRUE,digits=17)
}
