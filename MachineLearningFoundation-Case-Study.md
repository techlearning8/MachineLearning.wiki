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
  
`sqft_model=graphlab.linear_regression.create(train_data,target='price',features=['sqft_living'])  
  
  `  

3. Evaluate simple model(Calculate RMSE)
*      Calculate mean  
`print test_data['price'].mean()  
`
*      Pass test data to evaluate model created in step3  
`print sqft_model.evaluate(test_data)  
`  

4. Show prediction
*      Plot graph using test data  
`import matplotlib.pyplot as plt  
%matplotlib inline  
plt.plot(test_data['sqft_living'],test_data['price'],'.',
        test_data['sqft_living'],sqft_model.predict(test_data),'-')  
  
`
*      Identify the regression coefficient  
`sqft_model.get('coefficients')  
`

_For repeat regression_
1. Use more features- Pass features in feature=['','','',''] array  
`my_features = ['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 'zipcode']  
`
1. Set and view the data(set cordinate/plot)  
`sales.show(view='BoxWhisker Plot', x='zipcode', y='price')  
`
1. Build regression model with more feature  
`my_features_model = graphlab.linear_regression.create(train_data,target='price',features=my_features,validation_set=None) 
 
`
1. Compare result with simple model and adding more feature(RMSE)  
`print sqft_model.evaluate(test_data)  

print my_features_model.evaluate(test_data)  

`

Classification: Analyzing sentiments
***
**Classification modelling:**
_A (linear) classifier_:Will use training data to learn a weight . output is weighted sum of input.  

Decision boundary separates
positive & negative predictions  
• For linear classifiers:  
- When 2 weights are non-zero: line
- When 3 weights are non-zero: plane
- When many weights are non-zero: hyperplane  
• For more general classifiers: more complicated shapes  

![](https://github.com/techlearning8/MachineLearning/blob/master/images/Training.JPG)

![](https://github.com/techlearning8/MachineLearning/blob/master/images/mistakes.JPG)

***
**Classification of errors and accuracy:**  
**Error= 1- accuracy**
![](https://github.com/techlearning8/MachineLearning/blob/master/images/Classification_errorandaccuracy.JPG)



![](https://github.com/techlearning8/MachineLearning/blob/master/images/Confusion%26Accuracy.JPG)

**Learning curve:** More the training data ,less the test error

![](https://github.com/techlearning8/MachineLearning/blob/master/images/Capture.JPG)

### Classification ML Block:  

![](https://github.com/techlearning8/MachineLearning/blob/master/images/classificationMLBlock.JPG)


###Classification Summary:

• Identify a classification problem and some common applications  
• Describe decision boundaries and linear classifiers  
• Train a classifier  
• Measure its error  
- Some rules of thumb for good accuracy  
• Interpret the types of error associated with classification  
• Describe the tradeoffs between model bias and data set size  
• Use class probability to express degree of confidence in prediction  

**Case Study#2: Predict sentiments from product reviews:(Programming)**
***
Steps :
**1. Load/Read the data:**
`import graphlab  
**Limit number of worker processes. This preserves system memory, which prevents hosted notebooks from crashing.** 
graphlab.set_runtime_config('GRAPHLAB_DEFAULT_NUM_PYLAMBDA_WORKERS', 4)  

products = graphlab.SFrame('amazon_baby.gl/')`  

**2. Build the word count vector for each review: ** 
`products['word_count'] = graphlab.text_analytics.count_words(products['review'])`  
products['name'].show()  

**3. Examining the reviews for most-sold product: 'Vulli Sophie the Giraffe Teether'**  
giraffe_reviews = products[products['name'] == 'Vulli Sophie the Giraffe Teether']    
len(giraffe_reviews)  
giraffe_reviews['rating'].show(view='Categorical')  

**4. Build a sentiment classifier:**  
products['rating'].show(view='Categorical')  
# ignore all 3* reviews  
products = products[products['rating'] != 3]  

# positive sentiment = 4* or 5* reviews  
products['sentiment'] = products['rating'] >=4  

products.head()  

**5. Train the sentiment classifier**  
train_data,test_data = products.random_split(.8, seed=0)  
sentiment_model = graphlab.logistic_classifier.create(train_data,
                                                     target='sentiment',
                                                     features=['word_count'],
                                                     validation_set=test_data)  

**6. Evaluate the sentiment model**  
sentiment_model.evaluate(test_data, metric='roc_curve')  

**7. Applying the learned model to understand sentiment for Giraffe**  
giraffe_reviews['predicted_sentiment'] = sentiment_model.predict(giraffe_reviews, output_type='probability')   
giraffe_reviews.head()  

**8.Sort the reviews based on the predicted sentiment and explore**  
giraffe_reviews = giraffe_reviews.sort('predicted_sentiment', ascending=False)  
giraffe_reviews.head()  
   
**9.Most positive reviews for the giraffe**  
giraffe_reviews[0]['review']  
giraffe_reviews[1]['review']  

**10. Most negative reviews for the giraffe**  
giraffe_reviews[-1]['review']  
giraffe_reviews[-2]['review']  
  

***
Week 4: Clustering and Similarity
***
**Document Retrieval  **
Document Representation :   
Bag of word model: 1. Ignore order of words 2. Count # of instances of each word in vocabluary
**Measuring Similarity**  
Multiply the each word weightage(vector) by another vector and add
![](https://github.com/techlearning8/MachineLearning/blob/master/images/MeasuringSimailarity.JPG)

Hypothesis: If two vector multiplication is 0 it means documents are not similar. More the sum of multiplication ,more similar is the document  
If documents are duplicated then use normalize(Sum of root of weightage)  
Issue with word counts: Common words can be in document which does not make sense to measure similarity(the, player,field,goal)  
Identify rare words.
Emphasize words appearing in few doc: #of docs containing w in corpus

**Prioritizing important words(term frequency inverse document frequency)**  
***Term Frequency***  : Count the number of words in current document user is reading(same as word count).The weight of a term that occurs in a document is simply proportional to the term frequency.  
  
**Inverse document frequency**: diminishes the weight of terms that occur very frequently in the document set and increases the weight of terms that occur rarely.
_Example:_

Consider a document containing 100 words wherein the word cat appears 3 times. The term frequency (i.e., tf) for cat is then (3 / 100) = 0.03. Now, assume we have 10 million documents and the word cat appears in one thousand of these. Then, the inverse document frequency (i.e., idf) is calculated as log(10,000,000 / 1,000) = 4. Thus, the Tf-idf weight is the product of these quantities: 0.03 * 4 = 0.12.

![](https://github.com/techlearning8/MachineLearning/blob/master/images/tfIdf.JPG)

### Retrieving similar document:  
Input: Query article  
Output: Most Similar article  
Algorithm: Search over each article in corpus 
Compute similarity(s)  
if s>Best_s record and set Best_s=s  
Keep list of k similar article in priority order as Output  
  
### Clustering Models and Algorithm
Clustering: No label provided, want to uncover clustering structure  
Input: docs as vectors  
Output: Cluster labels  

_Goal: Discover group(clusters) of related articles_  
_Multiclass classification Error: Don't know which cluster article will fall in to_    

Cluster defined by: centre and shape(spread)  
Assign observation(doc) to cluster(topic label)  : Score under cluster is higher than others  or find distance between cluster center  

**K-means (a clustering algorithm)**  
Assume:  
Similarity metric =distance to cluster center (smaller is better)  

Steps:
0. Initialize cluster centers  
1. Assign observations to closest cluster center  
2. Revise cluster centers as mean of assigned observations  
3. Repeat 1 &2 under convergence

Programming:
***
Steps:
1. Load the data  
`people = graphlab.SFrame('people_wiki.gl/')`  
  
2. Get the word counts and add the word count of an article  as column in table
`people['word_count'] = graphlab.text_analytics.count_words(people['text'])  
`
3. Compute tfidf and add tfIdf column in all documents  
`tfidf = graphlab.text_analytics.tf_idf(people['word_count'])  
  
people['tfidf'] = tfidf`
4. Compute distance between few people(based on tfidf)  
`clinton = people[people['name'] == 'Bill Clinton']  
beckham = people[people['name'] == 'David Beckham']  
graphlab.distances.cosine(obama['tfidf'][0],clinton['tfidf'][0])`  

5. Build and apply nearest neighbor model  
`knn_model = graphlab.nearest_neighbors.create(people,features=['tfidf'],label='name')  
knn_model.query(obama)`  

_Practice: _
swift = people[people['name'] == 'Taylor Swift']  
knn_model.query(swift)


***
UseCase :4 : Recommending Products
***
Personalization: Connect users and items  

Recommendation combines global and session interest  
**Building a recommender system:**   
1. Simplest Approach:  Popularity  
Rank by global popularity  
Limitation: No personalization  

**Add personalization using classification:**  
**Pros**:  
Personalized: Considers user info & purchase history  
Feature can capture context: What I just saw,time of the day
User history: Age of user
**Limitation:**  
Features not available  
**2. People who bought this also bought  **
_CO-occurrence matrix_  
Matrix C: 
store #users who bought both items i & j
- (# items x # items)matrix
- Symmetric :#purchasing i & j same as # for j & i (Cij=Cji)
Limitation: no history



***
Matrix completion task:  
Rating(u,v) is the recommendation- product of two vectors
where u is user and v is movie  
Larger vector(value) in case of agreement . Smaller value of vector multiplication in case of disareement

***
Performmance metric for recommender system:
1. Classification accuracy (liked vs. not liked) 
2. Precision(liked & shown)  
3. Recommend everything: Precision is smallest(Recall=1)
4. Optimal recommender is the fix for recommend everything(Recall=1 &Precision=1)
5. Precision recall curve: Vary threshold on # of items(For each setting calculate recall and precision)  

Recall=no.of item like & shown(intersection)/No. of items liked  

Precision= no.of items liked & no.of items recommended(intersection)/no. of total recommended items

Flow chart: 

![](https://github.com/techlearning8/MachineLearning/blob/master/images/FLowChart_RecommenderSystem.JPG)



***

## Deep Learning- Searching for Images  
**Visual Product recomender**  
_Features are key part f machine learning_  
Neural networks-->Non linear representation of data    
Graph representation of classifier (useful for defining neural networks)  
![](https://github.com/techlearning8/MachineLearning/blob/master/images/graph_classified_NW.JPG)

> An input of zero is an edge case: there is no hard and fast rule as to whether the perceptron should output 0 or 1. Each implementation should pick one way and output the same value for all inputs of zero.

![](https://github.com/techlearning8/MachineLearning/blob/master/images/St_Image_Classification.JPG)

**Image classification using Deep Learning Features**  
1. Load the data  
`import graphlab  
image_train=graphlab.SFrame('image_train_data/')
image_test=graphlab.SFrame('image_test_data/')  
graphlab.canvas.set_target('ipynb')`  
2. Train the classifier  
`deep_features_model=graphlab.logistic_classifier.create(image_train,features=['deep_features'],target='label')  
`  
3. Apply deep features model to first few images of test set  
`deep_features_model.predict(image_test[0:3])`  
4. Evaluate the accuracy  
`deep_features_model.evaluate(image_test)`





















