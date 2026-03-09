import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def engineer_features(titanic_data):
    # 1. Handle missing values
    titanic_data['Age'] = titanic_data['Age'].fillna(titanic_data['Age'].median())
    titanic_data['Fare'] = titanic_data['Fare'].fillna(titanic_data['Fare'].median())
    titanic_data['Embarked'] = titanic_data['Embarked'].fillna(titanic_data['Embarked'].mode()[0])

    # 2. Derived features
    titanic_data["FamilySize"] = titanic_data["SibSp"] + titanic_data["Parch"] + 1
    titanic_data["IsAlone"] = (titanic_data["FamilySize"] == 1).astype(int)
    titanic_data["Fare_per_person"] = titanic_data["Fare"] / titanic_data["FamilySize"]

    # 3. Interaction features
    titanic_data["Pclass_Fare"] = titanic_data["Pclass"] * titanic_data["Fare_per_person"]

    # 4. Extract Title from Name
    titanic_data['Title'] = titanic_data['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    titanic_data['Title'] = titanic_data['Title'].replace(
        ['Lady','Countess','Capt','Col','Don','Dr','Major','Rev','Sir','Jonkheer','Dona'],
        'Other'
    )
    title_map = {'Mr': 1, 'Mrs': 2, 'Miss': 3, 'Master': 4, 'Other': 0}
    titanic_data["TitleNum"] = titanic_data["Title"].map(title_map)
    titanic_data["Age_Title"] = titanic_data["Age"] * titanic_data["TitleNum"]

    # 5. Deck extraction from Cabin
    titanic_data["Deck"] = titanic_data["Cabin"].str[0].fillna("Unknown")

    # 6. Age groups
    def age_group(age):
        if age < 13: return "Child"
        elif age < 20: return "Teen"
        elif age < 60: return "Adult"
        else: return "Senior"
    titanic_data["AgeGroup"] = titanic_data["Age"].apply(age_group)
    categories = ["Child", "Teen", "Adult", "Senior"]
    titanic_data["AgeGroup"] = pd.Categorical(titanic_data["AgeGroup"], categories=categories)

    # 8. Standardize numeric features
    scaler = StandardScaler()
    numeric_features = ["Age", "Fare", "Fare_per_person", "FamilySize"]
    titanic_data[numeric_features] = scaler.fit_transform(titanic_data[numeric_features])

    # 9. One-hot encode categorical features
    titanic_data = pd.get_dummies(
        titanic_data, 
        columns=["Sex", "Embarked", "Title", "Deck", "AgeGroup"], 
        drop_first=True
    )

    return titanic_data