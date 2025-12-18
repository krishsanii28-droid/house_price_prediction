from flask import Flask,render_template,jsonify,request


import pandas as pd
import numpy as np

df = pd.read_csv('./homeprices.csv')

df.head()

df.isnull().sum()

median = df['bedrooms'].median()
df1= df.fillna(median)
df1

features = df[['area','bedrooms','age']]
features

labels = df['price']
labels

fea = df1.drop('price',axis=1) 
fea

from sklearn import linear_model
linear = linear_model.LinearRegression()
linear.fit(fea,labels)


app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():
    data = request.json
    area = float(data["area"])
    age = float(data["age"])
    bedrooms = float(data["bedrooms"])

    prediction =linear.predict([[area, bedrooms, age]])
    print("the area is",area)
    return jsonify({"predicted_value":prediction[0]})


if __name__=="__main__":
    app.run(debug=True)