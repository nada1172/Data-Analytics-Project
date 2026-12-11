# =====================================================================
# IS 6114 - Data Analytics Project
# Part 3: Machine Learning Model  (report Section 6)
#
# Goal  : predict whether a person earns more than $50K per year
# Input : data/processed/adult_clean.rds  (saved by the data wrangling script)
# Run   : from the project root folder, after Part 1 (wrangling)
# Output: results/  -> tables (.csv), saved models (.rds), session info
#         figures/  -> Figures 11-15 for the report (.png)
#
# Models: Logistic Regression (baseline) vs Random Forest (main model)
# Method: train/test split from the original files, 5-fold
#         cross-validation, grid search for hyperparameters, and
#         evaluation on the held-out test set.
# =====================================================================


# ---- 0. Setup --------------------------------------------------------

# Install any missing package, then load all of them
pkgs <- c("ranger", "pROC", "ggplot2", "dplyr", "tidyr")
missing_pkgs <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) install.packages(missing_pkgs)
invisible(lapply(pkgs, library, character.only = TRUE))

# Fixed seed so anyone who runs the script gets the same results
set.seed(2026)

dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# Chart colors (same blue/pink style as the EDA figures)
col_rf  <- "#2F7BC4"   # Random Forest
col_log <- "#D6457A"   # Logistic Regression


# ---- 1. Load the clean data -----------------------------------------

# Same file and folder used by Part 2 (EDA and statistical analysis)
df <- readRDS("data/processed/adult_clean.rds")

# Features used by the models.
# Left out on purpose:
#   native_country  -> 41 levels; replaced by the 'region' column
#   capital_net     -> same information as capital_gain - capital_loss
#   age_group       -> same information as age
#   gain_99999_flag -> already captured by capital_gain
#   source          -> only tells us train/test, not a person feature
features <- c("age", "education_num", "hours_per_week",
              "capital_gain", "capital_loss",
              "workclass", "marital_status", "occupation",
              "relationship", "race", "sex", "region")

needed <- c(features, "income")
not_found <- setdiff(needed, names(df))
if (length(not_found) > 0) {
  stop("These columns are missing from adult_clean.rds: ",
       paste(not_found, collapse = ", "))
}


# ---- 2. Prepare the target ------------------------------------------

# Keep high as the positive class for evaluation.
df$income_class <- factor(
  ifelse(as.integer(as.character(df$income)) == 1, "high", "low"),
  levels = c("high", "low")
)

# Text columns must be factors
for (col in features) {
  if (is.character(df[[col]])) df[[col]] <- factor(df[[col]])
}


# ---- 3. Train / test split ------------------------------------------

# We keep the original split from UCI: adult.data = train, adult.test = test.
# This is the same training subset used for the logistic regression in Part 2.
# The test set is NOT touched until the final evaluation (step 7).
stopifnot("source" %in% names(df), all(df$source %in% c("train", "test")))
is_train <- df$source == "train"
train_df <- df[is_train,  c(features, "income_class")]
test_df  <- df[!is_train, c(features, "income_class")]

cat("Train rows:", nrow(train_df), "| Test rows:", nrow(test_df), "\n")
cat("Share of >50K - train:", round(mean(train_df$income_class == "high"), 3),
    "| test:", round(mean(test_df$income_class == "high"), 3), "\n")


# ---- 4. Cross-validation setup --------------------------------------

# 5-fold CV: the training data is cut into 5 parts. Each time the model
# learns from 4 parts and is scored on the 5th, five times in total.
# Both models use the SAME folds, so the comparison is fair.
# Stratified validation indices, shared by both models.
fold_id <- integer(nrow(train_df))
for (cl in levels(train_df$income_class)) {
  idx <- which(train_df$income_class == cl)
  fold_id[idx] <- sample(rep(seq_len(5), length.out = length(idx)))
}
folds <- lapply(seq_len(5), function(k) which(fold_id == k))
# Use training-defined dummy columns, as in the original formula interface.
x <- model.matrix(~ ., train_df[, features, drop = FALSE])[, -1, drop = FALSE]
xt <- model.matrix(~ ., test_df[, features, drop = FALSE],
                   contrasts.arg = attr(model.matrix(~ ., train_df[, features, drop = FALSE]), "contrasts"))[, -1, drop = FALSE]
stopifnot(identical(colnames(x), colnames(xt)))
original_names <- colnames(x)
colnames(x) <- colnames(xt) <- make.names(colnames(x), unique = TRUE)
y <- train_df$income_class
score <- function(p, actual) {
  c(ROC = as.numeric(pROC::auc(pROC::roc(actual, p, levels = c("low", "high"), direction = "<", quiet = TRUE))),
    Sens = mean(p[actual == "high"] >= .5), Spec = mean(p[actual == "low"] < .5))
}
fit_log <- function(x, y) {
  center <- colMeans(x); spread <- apply(x, 2, stats::sd)
  spread[spread == 0] <- 1
  z <- scale(x, center, spread)
  list(model = glm(y ~ ., data = data.frame(y = as.integer(y == "high"), z), family = binomial()), center = center, spread = spread)
}
pred_log <- function(fit, x) {
  as.numeric(predict(fit$model, newdata = data.frame(scale(x, fit$center, fit$spread)), type = "response"))
}
log_cv <- t(vapply(folds, function(v) {
  tr <- setdiff(seq_len(nrow(x)), v)
  score(pred_log(fit_log(x[tr, , drop = FALSE], y[tr]), x[v, , drop = FALSE]), y[v])
}, numeric(3)))
log_model <- fit_log(x, y)
rf_grid <- expand.grid(mtry = c(3, 6, 10, 15), splitrule = "gini", min.node.size = c(1, 10, 25), stringsAsFactors = FALSE)
fit_rf <- function(x, y, grid, seed, importance = "none") {
  ranger::ranger(x = as.data.frame(x), y = y, probability = TRUE,
    mtry = grid$mtry, min.node.size = grid$min.node.size,
    splitrule = "gini", num.trees = 300, importance = importance,
    seed = seed, num.threads = 2)
}
rf_oof <- vector("list", nrow(rf_grid)); rf_cv <- vector("list", nrow(rf_grid))
for (i in seq_len(nrow(rf_grid))) {
  cat("Random Forest tuning:", i, "/", nrow(rf_grid), "\n"); flush.console()
  p <- numeric(nrow(x))
  scores <- t(vapply(seq_along(folds), function(k) {
    v <- folds[[k]]; tr <- setdiff(seq_len(nrow(x)), v)
    fit <- fit_rf(x[tr, , drop = FALSE], y[tr], rf_grid[i, ], 2026 + i * 10 + k)
    p[v] <<- predict(fit, data = as.data.frame(x[v, , drop = FALSE]))$predictions[, "high"]
    score(p[v], y[v])
  }, numeric(3)))
  rf_oof[[i]] <- p; rf_cv[[i]] <- scores
}
cv_results <- cbind(rf_grid, do.call(rbind, lapply(rf_cv, function(z) {
  data.frame(ROC = mean(z[, "ROC"]), Sens = mean(z[, "Sens"]), Spec = mean(z[, "Spec"]), ROCSD = stats::sd(z[, "ROC"]))
})))
best <- which.max(cv_results$ROC)
rf_model <- fit_rf(x, y, rf_grid[best, ], 2026, "impurity")
cat("\nBest Random Forest settings:\n"); print(rf_grid[best, ])
write.csv(cv_results[order(-cv_results$ROC), c("mtry", "min.node.size", "ROC", "Sens", "Spec", "ROCSD")], "results/cv_tuning_results.csv", row.names = FALSE)
cv_summary <- rbind(Logistic = colMeans(log_cv), RandomForest = colMeans(rf_cv[[best]]))
capture.output(cv_summary, file = "results/cv_model_comparison.txt")
print(cv_summary)

# Figure 11: tuning results
fig11 <- ggplot(cv_results,
                aes(x = mtry, y = ROC,
                    linetype = factor(min.node.size),
                    shape    = factor(min.node.size))) +
  geom_line(color = col_rf, linewidth = 0.7) +
  geom_point(color = col_rf, size = 2.5) +
  labs(title = "Random Forest Tuning (5-fold CV)",
       x = "mtry (features tried at each split)",
       y = "Mean ROC-AUC",
       linetype = "min.node.size", shape = "min.node.size") +
  theme_minimal()
ggsave("figures/fig11_rf_tuning.png", fig11, width = 7, height = 4.5, dpi = 300, bg = "white")


# ---- 6. Choose a decision threshold (training data only) ------------

# By default a person is labeled "high" if probability > 0.5. With
# imbalanced classes this misses many high earners. We test thresholds on
# the OUT-OF-FOLD CV predictions (training data only, no leakage) and keep
# the one with the best F1 score.
f1_score <- function(pred, actual) {
  tp <- sum(pred == "high" & actual == "high")
  fp <- sum(pred == "high" & actual == "low")
  fn <- sum(pred == "low"  & actual == "high")
  if (tp == 0) return(0)
  precision <- tp / (tp + fp)
  recall    <- tp / (tp + fn)
  2 * precision * recall / (precision + recall)
}

oof <- data.frame(high = rf_oof[[best]], obs = y)
thresholds <- seq(0.10, 0.90, by = 0.05)
threshold_scores <- data.frame(
  threshold = thresholds,
  F1 = sapply(thresholds, function(t) {
    pred <- ifelse(oof$high >= t, "high", "low")
    f1_score(pred, oof$obs)
  })
)
best_threshold <- threshold_scores$threshold[which.max(threshold_scores$F1)]
cat("\nBest threshold from CV:", best_threshold, "\n")

# Figure 12: F1 by threshold
fig12 <- ggplot(threshold_scores, aes(threshold, F1)) +
  geom_line(color = col_rf, linewidth = 0.7) +
  geom_point(color = col_rf, size = 2.5) +
  geom_vline(xintercept = c(0.5, best_threshold),
             linetype = c("dashed", "solid"), color = "grey40") +
  annotate("text", x = best_threshold, y = min(threshold_scores$F1),
           label = paste("chosen =", best_threshold), hjust = -0.1, size = 3.5) +
  annotate("text", x = 0.5, y = max(threshold_scores$F1),
           label = "default 0.5", hjust = -0.1, size = 3.5) +
  labs(title = "F1 Score by Decision Threshold (Random Forest, CV)",
       x = "Threshold", y = "F1 score") +
  theme_minimal()
ggsave("figures/fig12_threshold_f1.png", fig12, width = 7, height = 4.5, dpi = 300, bg = "white")


# ---- 7. Final evaluation on the test set ----------------------------

# Probability of "high" for every test row
prob_log <- pred_log(log_model, xt)
prob_rf  <- predict(rf_model, data = as.data.frame(xt))$predictions[, "high"]
actual   <- test_df$income_class

to_class <- function(prob, t) factor(ifelse(prob >= t, "high", "low"),
                                     levels = c("high", "low"))

# Compute the same metrics directly from the confusion matrix.
confusion <- function(pred, actual) {
  table(Prediction = pred, Reference = actual)
}
evaluate <- function(name, prob, t) {
  cm <- confusion(to_class(prob, t), actual)
  tp <- cm["high", "high"]; fp <- cm["high", "low"]
  fn <- cm["low", "high"]; tn <- cm["low", "low"]
  n <- sum(cm); acc <- (tp + tn) / n
  pe <- sum(rowSums(cm) * colSums(cm)) / n^2
  precision <- if (tp + fp == 0) NA_real_ else tp / (tp + fp)
  recall <- tp / (tp + fn)
  data.frame(Model = name, Threshold = t, Accuracy = acc,
    Balanced_Accuracy = (recall + tn / (tn + fp)) / 2,
    Precision = precision, Recall = recall, F1 = 2 * tp / (2 * tp + fp + fn),
    ROC_AUC = unname(score(prob, actual)["ROC"]), Kappa = (acc - pe) / (1 - pe))
}

test_metrics <- rbind(
  evaluate("Logistic Regression", prob_log, 0.5),
  evaluate("Random Forest",       prob_rf,  0.5),
  evaluate("Random Forest",       prob_rf,  best_threshold)
)
test_metrics[, -(1:2)] <- round(test_metrics[, -(1:2)], 4)
write.csv(test_metrics, "results/test_metrics.csv", row.names = FALSE)
cat("\nTest set results:\n")
print(test_metrics)

# Majority-class baseline: what accuracy do we get by always saying "low"?
cat("\nAlways predicting <=50K would give accuracy:",
    round(mean(actual == "low"), 4), "\n")

# Full confusion matrix of the final model, saved as text
cm_final <- confusion(to_class(prob_rf, best_threshold), actual)
capture.output(cm_final, evaluate("Random Forest", prob_rf, best_threshold),
               mcnemar.test(cm_final), file = "results/confusion_matrix_rf.txt")
# Figure 13: confusion matrix of the final model
cm_df <- as.data.frame(cm_final)
fig13 <- ggplot(cm_df, aes(Reference, Prediction, fill = Freq)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = format(Freq, big.mark = ",")), size = 5) +
  scale_fill_gradient(low = "#EAF2FA", high = col_rf) +
  scale_x_discrete(labels = c(high = ">50K", low = "<=50K")) +
  scale_y_discrete(labels = c(high = ">50K", low = "<=50K"), limits = rev) +
  labs(title = paste0("Confusion Matrix - Random Forest (threshold = ",
                      best_threshold, ")"),
       x = "Actual income", y = "Predicted income") +
  theme_minimal() +
  theme(legend.position = "none")
ggsave("figures/fig13_confusion_matrix.png", fig13, width = 6, height = 5, dpi = 300, bg = "white")

# Figure 14: ROC curves of both models
roc_log <- roc(actual, prob_log, levels = c("low", "high"), direction = "<", quiet = TRUE)
roc_rf  <- roc(actual, prob_rf,  levels = c("low", "high"), direction = "<", quiet = TRUE)
roc_df <- rbind(
  data.frame(FPR = 1 - roc_log$specificities, TPR = roc_log$sensitivities,
             Model = sprintf("Logistic Regression (AUC = %.3f)", auc(roc_log))),
  data.frame(FPR = 1 - roc_rf$specificities,  TPR = roc_rf$sensitivities,
             Model = sprintf("Random Forest (AUC = %.3f)", auc(roc_rf)))
)
fig14 <- ggplot(roc_df, aes(FPR, TPR, color = Model)) +
  geom_line(linewidth = 0.8) +
  geom_abline(linetype = "dashed", color = "grey60") +
  scale_color_manual(values = c(col_log, col_rf)) +
  coord_equal() +
  labs(title = "ROC Curves on the Test Set",
       x = "False Positive Rate (1 - Specificity)",
       y = "True Positive Rate (Recall)", color = NULL) +
  theme_minimal() +
  theme(legend.position = "bottom", legend.direction = "vertical")
ggsave("figures/fig14_roc_curves.png", fig14, width = 6, height = 6.5, dpi = 300, bg = "white")

# Figure 15: top 15 most important features
imp <- rf_model$variable.importance
importance_df <- data.frame(Feature = original_names[match(names(imp), colnames(x))], Overall = 100 * imp / max(imp))
importance_df <- importance_df %>%
  arrange(desc(Overall)) %>%
  head(15)
write.csv(importance_df, "results/feature_importance.csv", row.names = FALSE)

fig15 <- ggplot(importance_df, aes(x = reorder(Feature, Overall), y = Overall)) +
  geom_col(fill = col_rf, width = 0.7) +
  coord_flip() +
  labs(title = "Top 15 Features - Random Forest",
       x = NULL, y = "Relative importance (0-100)") +
  theme_minimal()
ggsave("figures/fig15_feature_importance.png", fig15, width = 7, height = 5.5, dpi = 300, bg = "white")


# ---- 8. Save models and session info --------------------------------

saveRDS(log_model, "results/logistic_model.rds")
saveRDS(rf_model,  "results/random_forest_model.rds")
writeLines(capture.output(sessionInfo()), "results/session_info.txt")

cat("\nDone. Tables are in results/ and figures are in figures/\n")
