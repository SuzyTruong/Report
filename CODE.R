#Import dataset
SDSS_DR18 = read.csv("~/Desktop/SDSS_DR18.csv", header = TRUE)
#Clean data and remove unnecessary variables
objects = SDSS_DR18[, -c(1,2,10,11,12,13,14,15,16)]
#Convert the categorical variable into factor
objects$class = as.factor(objects$class)
#Fit the LDA model with 33 predictors
library(MASS)
set.seed(100)
lda.objects = lda(class~., data = objects)
lda.objects
#Find significant predictors in predicting class
round(abs(lda.objects$scaling), 3) 
significant_predictors = c("u", "g", "r", "i", "z", "psfMag_u", 
                           "psfMag_r", "psfMag_g", "psfMag_i", 
                           "psfMag_z", "redshift", "class")
objects2 = objects[ ,significant_predictors]
#Splitting the observed data and running for 10 iterations
lda.error = rep(0,10)
for (i in 1:10){
  set.seed(i)
  sample_i = sample(1:nrow(objects2), nrow(objects2)*0.8)
  train_set = objects2[sample_i,]
  test_set = objects2[-sample_i,]
  fit.lda = lda(class ~., data = train_set)
  pred = predict(fit.lda, newdata = test_set)
  lda.error[i] = mean(pred$class != test_set$class)
}
#Calculate the mean test prediction error of the model for all of the 10 iterations
mce.lda = mean(lda.error)




#Decision Tree model
library(tree)
set.seed(100)
tree.objects = tree(class ~ ., data = train2)
summary(tree.objects)
plot(tree.objects)
text(tree.objects, pretty = 0)

#Splitting to training and test data (repeat 10 times)
library(tree)
tree.error = rep(0,10)
for (i in 1:10){
  set.seed(i)
  sample_i = sample(1:nrow(objects), nrow(objects)*0.8)
  train_t = objects[sample_i,]
  test_t = objects[-sample_i,]
  
  tree.objects.i = tree(class ~ ., data = train_t)
  
  plot(tree.objects.i)
  text(tree.objects.i, pretty = 0)
  
  yHat = predict(tree.objects.i, newdata = test_t, type = "class")
  tree.error[i] = mean(test_t$class != yHat)
}

#Calculate the mean test prediction error of the model for all of the 10 iterations
mce.tree = mean(tree.error)

#Pruning the tree using cross validation
library(boot)
cv.objects = cv.tree(tree.objects, FUN = prune.misclass)
plot(cv.objects$size, cv.objects$dev, type = "b", xlab = "size", ylab = "dev")
cv.objects

prune.objects = prune.misclass(tree.objects, best = 3)
plot(prune.objects)
text(prune.objects, pretty = 0)

cv.pred = predict(prune.objects, newdata = test2, type = "class")
mean(cv.pred != test2$class)

#Random Forest model
library(randomForest)
p = ncol(objects) - 1
B = 500
set.seed(100)
y.test = objects[-sample,"class"]
x.test = objects[-sample,-34]

rf.objects = randomForest(class ~., data = objects,
                            subset = sample,
                            xtest = x.test, ytest = y.test,
                            ntree = B,
                            mtry = sqrt(p),
                            importance = TRUE,
                            keep.forest = TRUE)

#Find most important variables
varImpPlot(rf.objects)

#Splitting to training and test data (repeat 10 times)
library(randomForest)
rf.error = rep(0,10)
for (i in 1:10){
  set.seed(i)
  sample_i = sample(1:nrow(objects), nrow(objects)*0.8)
  y.test = objects[-sample_i,"class"]
  x.test = objects[-sample_i,-34]
  
  rf.objects.i = randomForest(class ~., data = objects,
                              subset = sample_i,
                              xtest = x.test, ytest = y,
                              ntree = B,
                              mtry = sqrt(p),
                              importance = TRUE,
                              keep.forest = TRUE)
  
  yHat = predict(rf.objects.i, newdata = objects[-sample_i,], type = "class")
  rf.error[i] = mean(y.test != yHat)
}

#Calculate the mean test prediction error of the model for all of the 10 iterations
mce.rf = mean(rf.error)

#Combine all MSE together and compare
error.all = rbind(mce.lda, mce.tree, mce.rf)

colnames(error.all) = c("Test Misclassification Error")
rownames(error.all) = c("LDA","Decision Tree", "Random Forest")
round(error.all, 3)

