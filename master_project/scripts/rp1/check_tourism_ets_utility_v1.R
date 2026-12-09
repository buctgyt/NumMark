args <- commandArgs(TRUE)
root <- normalizePath(args[1]); out <- args[2]
dir.create(out,recursive=TRUE,showWarnings=FALSE)
stopifnot(!file.exists(file.path(out,"synthetic_started.json")))
jsonlite::write_json(list(started=as.character(Sys.time())),file.path(out,"synthetic_started.json"))
source(file.path(root,"scripts/rp1/tourism_ets_utility_adapter_v1.R"))
stopifnot(as.character(packageVersion("forecast"))=="8.12")
y <- ts(100+seq_len(120)*.3+20*sin(2*pi*seq_len(120)/12),start=c(2000,1),frequency=12)
w <- y; w[seq(1,120,2)] <- w[seq(1,120,2)]+.2
original <- forecast::ets(y)
reference <- as.numeric(forecast::forecast(original,h=24)$mean)
# Guard the native optimizer: fixed-model calls must never reach it.
trace("etsmodel",where=asNamespace("forecast"),tracer=quote(stop("unexpected optimizer")),print=FALSE)
clean <- ets_input_use(y,original)
changed <- ets_input_use(w,original)
untrace("etsmodel",where=asNamespace("forecast"))
trained <- ets_training_use(w,y)
# Independent state recursion with the saved trained model; no second fit.
manual <- forecast::ets(y,model=trained$fitted_model,use.initial.values=TRUE)
manual_prediction <- as.numeric(forecast::forecast(manual,h=24)$mean)
saveRDS(original,file.path(out,"synthetic_original.rds"))
saveRDS(trained$fitted_model,file.path(out,"synthetic_trained.rds"))
checks <- list(clean_replay_matches=isTRUE(all.equal(reference,clean$prediction,tolerance=1e-10)),
 fixed_branch_no_optimizer=TRUE,changed_input_changes_prediction=max(abs(changed$prediction-reference))>1e-8,
 training_evaluation_uses_clean_history=identical(as.numeric(trained$model$x),as.numeric(y)),
 training_fit_uses_marked_history=identical(as.numeric(trained$fitted_model$x),as.numeric(w)),
 training_matches_independent_filter=isTRUE(all.equal(trained$prediction,manual_prediction,tolerance=1e-10)),
 fixed_parameters_unchanged=identical(original$par,changed$model$par),
 finite_predictions=all(is.finite(c(changed$prediction,trained$prediction))))
stopifnot(all(unlist(checks)))
jsonlite::write_json(list(status="PASS",checks=checks,real_watermark_experiments=0,
 clean_max_difference=max(abs(reference-clean$prediction)),input_max_change=max(abs(changed$prediction-reference))),
 file.path(out,"synthetic_check.json"),pretty=TRUE,auto_unbox=TRUE,digits=17)
