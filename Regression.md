Content Summary
***


### Module#1: Simple Regression  .  [Link to detail - Simple Regression](http://www.evernote.com/l/AYubjK6xVkZN5KZETgXHk3njllIVAwADo-E/)
    Input and just fit a line to data  
Define best fit line by metric- > goodness of fit  
**Optimization technique(method) for goodness of fit:**  
_GRADIENT DESCENT :_ minimize intercept and slope(lower is better). Fnd out best intercept and slope  
_Get estimated parameters- interpret and use to form predictions_

 
Case Study in predicting house price  
***

**Regression Fundamentals**  
* Data  : input i.e sqft(x1),output i.e sale price(y1)
* Model  : Expected relationship between input and output (yi=f(xi)) 
* Task  :   
Cost of using a given line( Residual sum of square- sum of errors): RSS(wo,w1)  
Find best fit line : Minimize cost over all possible w0,w1  

***
Interpreting the coefficient:
y=w0 +w1x

Note: magnitude depends on units of both features and observations.










  
### Module#2: Multiple Regression  
    Fit more complex relationship than just a line  
    Incorporate more inputs(features), eg: squarefeet,bathroom,year of built  
  
###  Module#3: Assessing Performance  
|Define - Measure of error:  
1. Training error
1. Test error
1. True(generalization)  
 Bias-variance tradeoff: 

### Module 4: Ridge Regression  

Ridge total cost= measure of fit +measure of model complexity
Choose balance (model complexity) using cross validation  

### Module#5: Feature Selection & Lasso Regression  
Selecting important feature selection out of big list  
Lasso total cost= measure of fit + (different) measure of model complexity  
_Lasso cost knocks out certain features_  
Optimization method to use: Coordinate descent algorithm  

### Module#6: Nearest Neighbor 
Identify similar houses  
  
Kernel Regression:  Identify average of most similar items  

**Summary:**  
Models: Linear Regression, Regularization: Ridge,Lasso, Nearest neighbor and Kernel regression  
Algorithms:  Gradient descent, Coordinate descent  
Concepts:  Loss function,bias variance trade off,cross validation,sparsity,overfitting,model selection, feature selection


    

