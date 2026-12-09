# Observation wrapper. Every modeling and scoring function is sourced unchanged.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==3)
BASE_DIR <- normalizePath(args[1])
METHOD <- args[2]
MODE <- args[3]
stopifnot(METHOD %in% c("pooled_regression", "catboost"), MODE %in% c("preflight", "real"))
OUT <- file.path(BASE_DIR,"observed")
dir.create(OUT,showWarnings=FALSE)
options(digits=17)
source(file.path(BASE_DIR,"experiments","fixed_horizon_functions.R"))
stopifnot(!failed_loading_catboost, as.character(packageVersion("catboost"))=="1.2.8")
capture.output(sessionInfo(),file=file.path(OUT,"sessionInfo.txt"))
write.csv(as.data.frame(installed.packages()[,c("Package","Version","Built")]),file.path(OUT,"packages.csv"),row.names=FALSE)
.fit_calls <- 0L
.forecast_calls <- 0L
.write_matrix <- function(x,name) write.table(x,file.path(OUT,name),row.names=FALSE,col.names=FALSE,sep=",",quote=FALSE)
.json <- function(x,name) jsonlite::write_json(x,file.path(OUT,name),auto_unbox=TRUE,pretty=TRUE,digits=17,null="null",na="null")
.capture_fit <- function(x,lag,h,method) {
  .fit_calls <<- .fit_calls+1L
  expected <- if(MODE=="real") 8380026L else 232L
  stopifnot(.fit_calls==1L,nrow(x)==expected,ncol(x)==lag+1L,identical(names(x),c("y",paste0("Lag",1:lag))))
  .json(list(method=method,rows=nrow(x),columns=names(x),lag=lag,horizon=h,fit_calls=.fit_calls),"fit_entry.json")
  .write_matrix(as.matrix(x[c(1,nrow(x)),]),"first_last_training_windows.csv")
  cat("OBSERVATION: native fit entered\n");flush.console()
}
.capture_model <- function(model,method,context,scales) {
  .forecast_calls <<- .forecast_calls+1L
  stopifnot(.forecast_calls==1L)
  .write_matrix(as.matrix(context),"normalized_context.csv")
  .write_matrix(as.matrix(scales),"training_means.csv")
  if(method=="catboost") {
    catboost.save_model(model,file.path(OUT,"model.cbm"))
    .json(catboost.get_model_params(model),"resolved_parameters.json")
  } else {
    # Remove only saved formula environment references; fitted values and QR retained.
    snapshot <- model
    environment(snapshot$formula) <- baseenv()
    attr(snapshot$terms,".Environment") <- baseenv()
    saveRDS(snapshot,file.path(OUT,"model.rds"),compress=FALSE)
    .write_matrix(as.matrix(coef(model)),"coefficients.csv")
    .json(list(family=model$family$family,link=model$family$link,rank=model$rank,converged=model$converged,formula=paste(deparse(model$formula),collapse=" "),iterations=model$iter),"resolved_parameters.json")
  }
  cat("OBSERVATION: native fitted model saved\n");flush.console()
}
.capture_raw <- function(x) {
  .write_matrix(x,"raw_forecasts.csv")
  .json(list(rows=nrow(x),columns=ncol(x),na_count=sum(is.na(x)),nonfinite_count=sum(!is.finite(x))),"raw_prediction_check.json")
}
.capture_score <- function(pred,target,training,seasonality) {
  .write_matrix(target,"targets.csv")
  .json(list(train_lengths=vapply(training,length,integer(1)),train_means=vapply(training,mean,numeric(1)),seasonality=seasonality,fit_calls=.fit_calls,forecast_calls=.forecast_calls),"score_entry.json")
}
trace("fit_model",tracer=quote(.capture_fit(fitting_data,lag,forecast_horizon,method)),print=FALSE)
trace("forec_recursive",tracer=quote(.capture_model(model,method,final_lags,series_means)),exit=quote(.capture_raw(returnValue())),print=FALSE)
trace("calculate_errors",tracer=quote(.capture_score(forecasts,test_set,training_set,seasonality)),print=FALSE)
if(MODE=="real") {
  do_fixed_horizon_global_forecasting("electricity_hourly",30,"electricity_hourly_dataset.tsf",METHOD,"series_name","start_timestamp",168,TRUE)
} else {
  do_fixed_horizon_global_forecasting("synthetic_preflight",30,"synthetic_preflight.tsf",METHOD,"series_name","start_timestamp",8,TRUE)
}
stopifnot(.fit_calls==1L,.forecast_calls==1L)
.json(list(status="completed",method=METHOD,mode=MODE,native_fit_calls=.fit_calls,native_forecast_calls=.forecast_calls,finished_at=format(Sys.time(),tz="UTC",usetz=TRUE)),"completed.json")
cat("AUTHOR SOURCE COMPLETED\n")
