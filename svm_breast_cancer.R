library(e1071)
library(caTools)
library(ggplot2)
library(caret)

data <- read.csv('social.csv')

# No Gender needed
data[, c("Age", "EstimatedSalary")] <- scale(data[, c("Age", "EstimatedSalary")])

set.seed(123)
split        <- sample.split(data$Purchased, SplitRatio = 0.75)
training_set <- subset(data, split == TRUE)
test_set     <- subset(data, split == FALSE)

training_set$Purchased <- as.factor(training_set$Purchased)
test_set$Purchased     <- as.factor(test_set$Purchased)

# Only Age + EstimatedSalary — matches the tutorial
classifier <- svm(Purchased ~ Age + EstimatedSalary,
                  data = training_set,
                  type = 'C-classification',
                  kernel = 'radial',
                  gamma = 0.1)

y_pred <- predict(classifier, newdata = test_set[, c("Age", "EstimatedSalary")])
confusionMatrix(table(test_set$Purchased, y_pred))

# Grid — no Gender column needed
X1 <- seq(min(training_set$Age)             - 1, max(training_set$Age)             + 1, length.out = 200)
X2 <- seq(min(training_set$EstimatedSalary) - 1, max(training_set$EstimatedSalary) + 1, length.out = 200)

grid_set        <- expand.grid(Age = X1, EstimatedSalary = X2)
grid_set$y_grid <- predict(classifier, newdata = grid_set)

ggplot() +
  geom_tile(data = grid_set,      aes(x = Age, y = EstimatedSalary, fill  = as.factor(y_grid)),    alpha = 0.3) +
  geom_point(data = training_set, aes(x = Age, y = EstimatedSalary, color = as.factor(Purchased)), size = 3, shape = 21) +
  scale_fill_manual(values  = c('coral1',  'aquamarine')) +
  scale_color_manual(values = c('green4', 'red3')) +
  labs(title = 'SVM Decision Boundary (Training set)', x = 'Age', y = 'Estimated Salary') +
  theme_minimal() +
  theme(legend.position = "none")
