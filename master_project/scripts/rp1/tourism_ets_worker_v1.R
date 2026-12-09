args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(args[1]); out <- normalizePath(args[2])
library(jsonlite)
library(forecast)
cfg <- fromJSON(file.path(root,"configs/rp1/tourism_ets_baseline_v1.json"))
stopifnot(as.character(packageVersion("forecast")) == cfg$forecast_version)
source(file.path(root,cfg$source_root,"models/local_univariate_models.R"))
train <- fromJSON(file.path(out,"training_inputs.json"),simplifyVector=FALSE)
stopifnot(length(train)==366)
writeLines(capture.output(sessionInfo()), file.path(out,"R_session.txt"))
write.csv(installed.packages()[,c("Package","Version","LibPath")],file.path(out,"R_packages.csv"),row.names=FALSE)
writeLines(capture.output(formals(forecast::ets)),file.path(out,"ets_defaults.txt"))
dir.create(file.path(out,"series"),showWarnings=FALSE)
set.seed(cfg$seed)
# Trace records the result of the original call without an additional fit.
trace("ets",where=asNamespace("forecast"),exit=quote({
  assign("last_ets_fit",returnValue(),envir=.GlobalEnv)
}),print=FALSE)
original_snaive <- get_snaive_forecasts
get_snaive_forecasts <- function(time_series,forecast_horizon) {
  fallback_used <<- TRUE
  original_snaive(time_series,forecast_horizon)
}
for (i in seq_along(train)) {
  item<-train[[i]]; id<-item$id
  dest<-file.path(out,"series",id)
  if(dir.exists(dest)) stop("Already started condition: ",id)
  dir.create(dest)
  writeLines(as.character(Sys.time()),file.path(dest,"started.txt"))
  x<-as.numeric(unlist(item$values))
  stopifnot(length(x)==item$n_train,all(is.finite(x)))
  series<-forecast::msts(x,start=as.numeric(unlist(item$start)),seasonal.periods=12)
  fallback_used<-FALSE; last_ets_fit<-NULL; warnings<-character(); error<-NULL
  began<-proc.time()[3]
  pred<-tryCatch(withCallingHandlers(get_ets_forecasts(series,24),warning=function(w) {
    warnings<<-c(warnings,conditionMessage(w)); invokeRestart("muffleWarning")
  }),error=function(e) {error<<-conditionMessage(e); NULL})
  elapsed<-unname(proc.time()[3]-began)
  valid<-length(pred)==24 && all(is.finite(pred)) && is.null(error)
  result<-list(id=id,n_train=length(x),valid=valid,fallback=fallback_used,error=error,
               warnings=warnings,seconds=elapsed,forecast=if(valid)as.numeric(pred) else NULL)
  if(!is.null(last_ets_fit) && inherits(last_ets_fit,"ets")) {
    saveRDS(last_ets_fit,file.path(dest,"model.rds"))
    result$model<-last_ets_fit$method
    result$parameters<-as.list(last_ets_fit$par)
    result$aicc<-last_ets_fit$aicc
  }
  write_json(result,file.path(dest,"result.json"),auto_unbox=TRUE,pretty=TRUE,digits=16,null="null")
  write_json(list(completed=i,total=366,last_id=id,alive=TRUE),file.path(out,"worker_progress.json"),auto_unbox=TRUE)
  cat(i,id,if(valid)"OK" else "ERROR",if(fallback_used)"FALLBACK" else "ETS",elapsed,"\n");flush.console()
}
untrace("ets",where=asNamespace("forecast"))
write_json(list(completed=366,total=366,alive=FALSE,status="completed"),file.path(out,"worker_progress.json"),auto_unbox=TRUE)
