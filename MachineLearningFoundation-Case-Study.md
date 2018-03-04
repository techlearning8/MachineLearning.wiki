**Machine Learning Pipeline**

![](http://4.bp.blogspot.com/-QeUh-PvlXoE/VtzunxjKeiI/AAAAAAAAANk/BQLJGyCfNSc/s1600/Screen%2BShot%2B2016-03-06%2Bat%2B9.59.27%2BPM.png)


***
**Case Study1: Predicting house prices**  
**_Data --> Regressions--> Intelligence  _**


***

_Steps to do regression: Case Study1: Predicting house prices_

1. Load data
`import graphlab  
sales=graphlab.SFrame('home_data.gl/')  
`

2. Create simple regression model
*     Split in to training and test data
`train_data,test_data=sales.random_split(.8,seed=0)`
*     Based on feature -create regression model  
`sqft_model=graphlab.linear_regression.create(train_data,target='price',features=['sqft_living'])  `
3. Evaluate simple model(Calculate RMSE)
*      Calculate mean
*      Pass test data to evaluate model created in step3
4. Show prediction
*      Plot graph using test data
*      Identify the regression coefficient

_For repeat regression_
1. Use more features- Pass features in feature=['','','',''] array
1. Set and view the data(set cordinate/plot)
1. Build regression model with more feature
1. Compare result with simple model and adding more feature(RMSE)


 



