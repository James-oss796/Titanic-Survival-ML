import pandas as pd
import seaborn as sns

def clean_titanic_data(titanic_data):

    # 1. Remove duplicates
    titanic_data = titanic_data.drop_duplicates()

    # 2. Handle missing values
    titanic_data['Age'] = titanic_data['Age'].fillna(titanic_data['Age'].median())

    titanic_data['Fare'] = titanic_data['Fare'].fillna(titanic_data['Fare'].median())

    titanic_data['Embarked'] = titanic_data['Embarked'].fillna(
        titanic_data['Embarked'].mode()[0]
    )

    titanic_data['Cabin'] = titanic_data['Cabin'].fillna('Unknown')
    
    # 3. Fix inconsistent text
    titanic_data['Sex'] = titanic_data['Sex'].str.strip().str.lower()
    titanic_data['Embarked'] = titanic_data['Embarked'].str.strip().str.upper()

    #4. Outlier Handling
sns.boxplot(titanic_data['Fare'])
sns.boxplot(titanic_data['Age'])
titanic_data['Fare'] = titanic_data['Fare'].clip(upper =300)
sns.boxplot(titanic_data['Fare'])
    #5. Train cleaned
titanic_data.to_csv("data/train_cleaned.csv", index = False)
