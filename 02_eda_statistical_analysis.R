# IS6114 - Data Analytics Project
# Part 2: EDA and Statistical Analysis

library(dplyr)
library(ggplot2)

# we first Load the cleaned dataset (from the previous data wrangling step)
adult <- readRDS("data/processed/adult_clean.rds")

# Load cleaned training data
train_model <- read.csv(
  "data/processed/adult_train_clean.csv"
)

# Select variables used in statistical analysis
train_model <- train_model %>%
  select(
    age,
    education_num,
    hours_per_week,
    capital_gain,
    capital_loss,
    sex,
    occupation,
    income
  ) %>%
  mutate(
    sex = factor(sex),
    occupation = factor(occupation)
  )

# Verify training data
dim(train_model)
str(train_model)

# Check dataset dimensions
dim(adult)

# Display the first 6 rows
head(adult)

# EDA: Descriptive Statistics

# 1) Age variable

mean(adult$age)
median(adult$age)
sd(adult$age)
min(adult$age)
max(adult$age)


# 2) Hours per Week variable

mean(adult$hours_per_week)
median(adult$hours_per_week)
sd(adult$hours_per_week)
min(adult$hours_per_week)
max(adult$hours_per_week)


# 3) Income Distribution (target variable)

table(adult$income)

# in percentages
prop.table(table(adult$income)) * 100


# EDA: Data Visualization
# 1) Age Histogram

ggplot(adult, aes(x = age)) +
  geom_histogram(
    binwidth = 5,
    fill = "steelblue",
    color = "white"
  ) +
  labs(
    title = "Age Distribution",
    x = "Age (Years)",
    y = "Number of Individuals"
  ) +
  theme_minimal()


# 2) Hours per Week Histogram

ggplot(adult, aes(x = hours_per_week)) +
  geom_histogram(
    binwidth = 5,
    fill = "pink",
    color = "white"
  ) +
  labs(
    title = "Distribution of Weekly Working Hours",
    x = "Hours Worked per Week",
    y = "Number of Individuals"
  ) +
  theme_minimal()


# 3) Hours per Week boxplot (to find outliers) 

ggplot(adult, aes(y = hours_per_week)) +
  geom_boxplot(
    fill = "lavender",
    color = "black"
  ) +
  labs(
    title = "Boxplot of Weekly Working Hours",
    y = "Hours Worked per Week"
  ) +
  theme_minimal()

# Boxplot Statistics - Weekly Working Hours

# Calculate quartiles (Q1, Q2, Q3)
quantile(adult$hours_per_week,
         probs = c(0.25, 0.50, 0.75))

#  IQR
IQR(adult$hours_per_week)

# boxplot statistics
boxplot.stats(adult$hours_per_week)$stats

# Count observations outside the whiskers (both upper and lower)
length(boxplot.stats(adult$hours_per_week)$out)


# 4) Bivariate Analysis
# Age + Income Boxplot

ggplot(adult, aes(
  x = factor(income),
  y = age,
  fill = factor(income)
)) +
  geom_boxplot() +
  scale_x_discrete(
    labels = c("<=50K", ">50K")
  ) +
  labs(
    title = "Age Distribution by Income Group",
    x = "Annual Income",
    y = "Age (Years)"
  ) +
  theme_minimal() +
  guides(fill = "none")


# Age statistics by income group

adult %>%
  group_by(income) %>%
  summarise(
    count = n(),
    mean_age = mean(age),
    median_age = median(age),
    sd_age = sd(age),
    min_age = min(age),
    max_age = max(age)
  )


# statistical analysis
# age vs income
#H0: mean of age in group 0 = mean of age in group 1
#H1: mean of age in group 0 != mean of age in group 1

age_ttest <- t.test(
  age ~ income,
  data = adult,
  var.equal = FALSE
)

print(age_ttest)


# Education vs Income
# Percentage earning >50K by education level

education_income <- adult %>%
  group_by(education) %>%
  summarise(
    total = n(),
    high_income = sum(income == 1),
    high_income_pct = mean(income == 1) * 100,
    .groups = "drop"
  ) %>%
  arrange(desc(high_income_pct))

print(education_income)


# Education + Income Bar Chart

ggplot(education_income,
       aes(x = reorder(education, high_income_pct),
           y = high_income_pct)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(
    title = "Percentage Earning >50K by Education Level",
    x = "Education Level",
    y = "Percentage Earning >50K"
  ) +
  theme_minimal()


# Chi-Square Test: Education vs Income

# H0: Education and income are independent
# H1: Education and income are associated

# contingency table
education_table <- table(adult$education, adult$income)

# Chi-Square Test
education_chisq <- chisq.test(education_table)

print(education_chisq)

# expected frequencies
min(education_chisq$expected)

# Percentage of expected cells below 5
mean(education_chisq$expected < 5) * 100


# Hours Worked per Week vs Income
# Descriptive Statistics

hours_income <- adult %>%
  group_by(income) %>%
  summarise(
    count = n(),
    mean_hours = mean(hours_per_week),
    median_hours = median(hours_per_week),
    sd_hours = sd(hours_per_week),
    min_hours = min(hours_per_week),
    max_hours = max(hours_per_week),
    .groups = "drop"
  )

print(hours_income)

# Hours Worked + Income Boxplot

ggplot(adult, aes(
  x = factor(income),
  y = hours_per_week,
  fill = factor(income)
)) +
  geom_boxplot() +
  scale_x_discrete(
    labels = c("<=50K", ">50K")
  ) +
  labs(
    title = "Weekly Working Hours by Income Group",
    x = "Annual Income",
    y = "Hours Worked per Week"
  ) +
  theme_minimal() +
  guides(fill = "none")


# Occupation + Income

# Percentage earning >50K by occupation

occupation_income <- adult %>%
  group_by(occupation) %>%
  summarise(
    total = n(),
    high_income = sum(income == 1),
    high_income_pct = mean(income == 1) * 100,
    .groups = "drop"
  ) %>%
  arrange(desc(high_income_pct))

print(occupation_income, n = Inf)


# Occupation + Income Bar Chart

ggplot(occupation_income,
       aes(x = reorder(occupation, high_income_pct),
           y = high_income_pct)) +
  geom_col(fill = "pink") +
  coord_flip() +
  labs(
    title = "Percentage Earning >50K by Occupation",
    x = "Occupation",
    y = "Percentage Earning >50K"
  ) +
  theme_minimal()

# Workclass + Income

workclass_income <- adult %>%
  group_by(workclass) %>%
  summarise(
    total = n(),
    high_income = sum(income == 1),
    high_income_pct = mean(income == 1) * 100,
    .groups = "drop"
  ) %>%
  arrange(desc(high_income_pct))

print(workclass_income, n = Inf)


# Income distribution across remaining categorical variables

variables <- c(
  "marital_status",
  "relationship",
  "sex",
  "race",
  "region"
)

for (var in variables) {
  
  cat("\n\n", var, "\n")
  
  result <- adult %>%
    group_by(.data[[var]]) %>%
    summarise(
      total = n(),
      high_income = sum(income == 1),
      high_income_pct = round(mean(income == 1) * 100, 2),
      .groups = "drop"
    ) %>%
    arrange(desc(high_income_pct))
  
  print(result, n = Inf)
}


# EDA: Correlation Analysis
# 1) Correlation Matrix - Numerical Variables

numeric_data <- adult %>%
  select(
    age,
    education_num,
    capital_gain,
    capital_loss,
    hours_per_week,
    income
  )

# Calculate Pearson Correlation
cor_matrix <- cor(
  numeric_data,
  use = "complete.obs",
  method = "pearson"
)

# Display Correlation Matrix
round(cor_matrix, 3)



# Correlation Heatmap

cor_df <- as.data.frame(as.table(cor_matrix))

ggplot(cor_df, aes(x = Var1, y = Var2, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = round(Freq, 2)), size = 3.5) +
  scale_fill_gradient2(
    low = "pink",
    mid = "white",
    high = "red",
    midpoint = 0,
    limits = c(-1, 1)
  ) +
  labs(
    title = "Correlation Matrix of Numerical Variables",
    x = "",
    y = "",
    fill = "Pearson r"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(
      angle = 45,
      hjust = 1
    )
  )


# EDA: Cramer's V Analysis
# 2) Categorical Variables vs Income

# Function to calculate Cramer's V
cramers_v <- function(x, y) {
  
  tbl <- table(x, y)
  
  chi <- suppressWarnings(
    chisq.test(tbl)
  )
  
  n <- sum(tbl)
  k <- min(nrow(tbl), ncol(tbl))
  
  sqrt(as.numeric(chi$statistic) / (n * (k - 1)))
}

# Categorical variables
categorical_vars <- c(
  "workclass",
  "marital_status",
  "occupation",
  "relationship",
  "race",
  "sex",
  "region"
)

# Calculate Cramer's V with income
cramers_results <- data.frame(
  Variable = categorical_vars,
  Cramers_V = sapply(
    categorical_vars,
    function(v) cramers_v(adult[[v]], adult$income)
  )
)

# Sort from strongest to weakest
cramers_results <- cramers_results[
  order(-cramers_results$Cramers_V),
]

print(cramers_results)


# Cramer's V Bar Chart

ggplot(cramers_results,
       aes(x = reorder(Variable, Cramers_V),
           y = Cramers_V)) +
  geom_col(fill = "lavender") +
  geom_text(
    aes(label = round(Cramers_V, 3)),
    hjust = -0.15,
    size = 3.5
  ) +
  coord_flip() +
  scale_y_continuous(
    limits = c(0, 0.55)
  ) +
  labs(
    title = "Association Between Categorical Variables and Income",
    x = "Categorical Variable",
    y = "Cramer's V"
  ) +
  theme_minimal()


# Multivariable Logistic Regression

# Model income using selected predictors
# income: 0 = <=50K, 1 = >50K

logistic_analysis <- glm(
  income ~ age +
    education_num +
    hours_per_week +
    capital_gain +
    capital_loss +
    sex +
    occupation,
  data = train_model,
  family = binomial(link = "logit")
)

# Display regression results
summary(logistic_analysis)

# Check model convergence
logistic_analysis$converged

# Check for rank deficiency
logistic_analysis$rank
ncol(model.matrix(logistic_analysis))

# Check AIC
AIC(logistic_analysis)


# Logistic Regression Diagnostics

# Check extreme fitted probabilities
model_prob <- fitted(logistic_analysis)

sum(model_prob < 1e-6 | model_prob > 1 - 1e-6)

# Check coefficient standard errors
coef_table <- summary(logistic_analysis)$coefficients

sort(coef_table[, "Std. Error"], decreasing = TRUE)



# Final Logistic Regression Results Table

regression_results <- data.frame(
  Variable = rownames(coef_table),
  Coefficient = round(coef_table[, "Estimate"], 4),
  Odds_Ratio = round(exp(coef_table[, "Estimate"]), 3),
  CI_Lower = round(exp(
    coef_table[, "Estimate"] -
      1.96 * coef_table[, "Std. Error"]
  ), 3),
  CI_Upper = round(exp(
    coef_table[, "Estimate"] +
      1.96 * coef_table[, "Std. Error"]
  ), 3),
  P_Value = signif(coef_table[, "Pr(>|z|)"], 3),
  row.names = NULL
)

print(regression_results, row.names = FALSE)


# Logistic Regression - Odds Ratio Forest Plot

# Calculate odds ratios and confidence intervals
forest_data <- data.frame(
  Variable = rownames(coef_table),
  OR = exp(coef_table[, "Estimate"]),
  Lower = exp(coef_table[, "Estimate"] -
                1.96 * coef_table[, "Std. Error"]),
  Upper = exp(coef_table[, "Estimate"] +
                1.96 * coef_table[, "Std. Error"]),
  P_Value = coef_table[, "Pr(>|z|)"]
)

# Remove intercept
forest_data <- subset(
  forest_data,
  Variable != "(Intercept)"
)

# Exclude capital variables from this visualization
# because their OR is measured per monetary unit
forest_plot_data <- subset(
  forest_data,
  !Variable %in% c("capital_gain", "capital_loss")
)

# Plot
ggplot(forest_plot_data,
       aes(x = reorder(Variable, OR), y = OR)) +
  geom_pointrange(
    aes(ymin = Lower, ymax = Upper),
    color = "steelblue",
    size = 0.5
  ) +
  geom_hline(
    yintercept = 1,
    linetype = "dashed",
    color = "red"
  ) +
  coord_flip() +
  scale_y_log10() +
  labs(
    title = "Odds Ratios for Income >50K",
    subtitle = "Logistic Regression with 95% Confidence Intervals",
    x = "Predictor",
    y = "Odds Ratio (Log Scale)"
  ) +
  theme_minimal()





