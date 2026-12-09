# Fixed forecast 8.12; no optimization in the input-use branch.
ets_input_use <- function(history, original_model, horizon=24L) {
  stopifnot(inherits(original_model,"ets"), all(is.finite(history)))
  updated <- forecast::ets(history, model=original_model, use.initial.values=TRUE)
  stopifnot(identical(updated$par,original_model$par),
            identical(updated$initstate,original_model$initstate),
            identical(updated$components,original_model$components))
  prediction <- as.numeric(forecast::forecast(updated,h=horizon)$mean)
  stopifnot(length(prediction)==horizon,all(is.finite(prediction)))
  list(prediction=prediction,model=updated)
}
ets_training_use <- function(watermarked_history, clean_history, horizon=24L) {
  stopifnot(length(watermarked_history)==length(clean_history),
            identical(tsp(watermarked_history),tsp(clean_history)))
  # Author's default ETS selection, once; marked observations enter likelihood.
  fitted <- forecast::ets(watermarked_history)
  result <- ets_input_use(clean_history,fitted,horizon)
  result$fitted_model <- fitted
  result
}
