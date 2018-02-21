Machine Learning
***

### Type of Machine Learning:  
1. Supervised Learning
1. Unsupervised Learning

**Supervised Learning**  
we are given a data set and already know what our correct output should look like, having the idea that there is a relationship between the input and the output.

**Category of Supervised Learning**  
1. _Regression_ : predict results within a continuous output  
1. _Classification_ :  map input variables into discrete categorie  

**Unsupervised Learning**  
* Approach problems with little or no idea what our results should look like. We can derive structure from data where we don't necessarily know the effect of the variables.
* No prediction on result
* Structure by clustering the data based on relationships among the variables in the data.

**Clustering** :  Take a collection of 1,000,000 different genes, and find a way to automatically group these genes into groups that are somehow similar or related by different variables, such as lifespan, location, roles, and so on.

**Non- clustering**: The "Cocktail Party Algorithm", allows you to find structure in a chaotic environment. (i.e. identifying individual voices and music from a mesh of sounds at a cocktail party.

### Models and Cost Function:
**Models**
 x(i) to denote the “input” variables  
y(i) to denote the “output” or target variable that we are trying to predict (price)  
(x(i),y(i)) is called a training example
X to denote the space of input values, and Y to denote the space of output values. In this example, X = Y = ℝ.  

**To describe the supervised learning problem slightly more formally, our goal is, given a training set, to learn a function h : X → Y so that h(x) is a “good” predictor for the corresponding value of y. For historical reasons, this function h is called a hypothesis.**  

**Pictorial representation of model:  **
![](https://d3c33hcgiwev3.cloudfront.net/imageAssetProxy.v1/H6qTdZmYEeaagxL7xdFKxA_2f0f671110e8f7446bb2b5b2f75a8874_Screenshot-2016-10-23-20.14.58.png?expiry=1519344000000&hmac=zCCJubvadiwVCo2uY92Az5-CoWcAjZB4uEg82pHiIZE)

**Cost Function(Squared error function)**
Measure the accuracy of our hypothesis function by using a cost function  
Average difference (actually a fancier version of an average) of all the results of the hypothesis with inputs from x's and the actual output y's.  
![](https://i.stack.imgur.com/O752N.png)

![](https://d3c33hcgiwev3.cloudfront.net/imageAssetProxy.v1/R2YF5Lj3EeajLxLfjQiSjg_110c901f58043f995a35b31431935290_Screen-Shot-2016-12-02-at-5.23.31-PM.png?expiry=1519344000000&hmac=frqxLrlvSpPLeZc_tsbJeG26JBXogHW9Kx22DiK3Br0)