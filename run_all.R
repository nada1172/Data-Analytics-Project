# Run from the project root containing data/raw/adult.data and adult.test.
stopifnot(file.exists("data/raw/adult.data"), file.exists("data/raw/adult.test"))
pkgs <- c("dplyr", "tidyr", "ggplot2", "ranger", "pROC")
missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly=TRUE)]
if(length(missing)) install.packages(missing, repos="https://cloud.r-project.org")
source("01_data_wrangling.R", print.eval=TRUE)
source("02_eda_statistical_analysis.R", print.eval=TRUE)
source("03_machine_learning.R", print.eval=TRUE)
