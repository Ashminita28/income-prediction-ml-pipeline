# Data Dictionary

## 1. Adult Census Income Dataset (UCI / OpenML)
**Objective**: Predict whether an individual's annual income exceeds $50K (`>50K` [1] vs. `<=50K` [0]).  
**Domain**: Demographic & Financial Economics  
**Target Variable**: `income` (`>50K` vs. `<=50K`)

| Feature | Data Type | Role | Description & Values |
| :--- | :--- | :--- | :--- |
| `age` | Integer | Numerical | Age of the individual (17 to 90 years) |
| `workclass` | String | Categorical | Employment sector (`Private`, `Self-emp-not-inc`, `Self-emp-inc`, `Federal-gov`, `Local-gov`, `State-gov`, `Without-pay`, `Never-worked`, `Unknown`) |
| `fnlwgt` | Integer | Dropped | Final sampling weight by Census Bureau (sociological expansion weight; dropped to avoid noise) |
| `education` | String | Dropped | Highest level of education attained (dropped due to 1:1 collinearity with `education_num`) |
| `education_num` | Integer | Numerical | Number of educational years completed (1 to 16) |
| `marital_status` | String | Categorical | Marital status (`Married-civ-spouse`, `Divorced`, `Never-married`, `Separated`, `Widowed`, `Married-spouse-absent`, `Married-AF-spouse`) |
| `occupation` | String | Categorical | Professional role (`Tech-support`, `Craft-repair`, `Other-service`, `Sales`, `Exec-managerial`, `Prof-specialty`, `Handlers-cleaners`, `Machine-op-inspct`, `Adm-clerical`, `Farming-fishing`, `Transport-moving`, `Priv-house-serv`, `Protective-serv`, `Armed-Forces`, `Unknown`) |
| `relationship` | String | Categorical | Family relationship status (`Wife`, `Own-child`, `Husband`, `Not-in-family`, `Other-relative`, `Unmarried`) |
| `race` | String | Categorical | Demographic race (`White`, `Asian-Pac-Islander`, `Amer-Indian-Eskimo`, `Other`, `Black`) |
| `sex` | String | Categorical | Biological sex (`Male`, `Female`) |
| `capital_gain` | Float/Int | Numerical | Recorded capital gains in USD (extreme top-coded cap at $99,999) |
| `capital_loss` | Float/Int | Numerical | Recorded capital losses in USD |
| `hours_per_week` | Integer | Numerical | Average working hours per week (1 to 99) |
| `native_country` | String | Categorical | Country of origin (42 countries, predominantly `United-States`) |
| `income` | String/Int | Target | Binary target class (`<=50K`: 0 [~76%], `>50K`: 1 [~24%]) |

---

## 2. California Housing Dataset (Scikit-Learn / StatLib)
**Objective**: Predict median house value (`MedHouseVal`) for California district block groups.  
**Domain**: Real Estate & Urban Economics  
**Target Variable**: `MedHouseVal` (Continuous, in $100,000s)

| Feature | Data Type | Description |
| :--- | :--- | :--- |
| `MedInc` | Float | Median income in block group (tens of thousands USD) |
| `HouseAge` | Float | Median house age in block group (years) |
| `AveRooms` | Float | Average number of rooms per household |
| `AveBedrms` | Float | Average number of bedrooms per household |
| `Population` | Float | Total population in block group |
| `AveOccup` | Float | Average household occupants count |
| `Latitude` | Float | Geographical latitude of block group |
| `Longitude` | Float | Geographical longitude of block group |
| `MedHouseVal` | Float | Target: Median house value for California districts ($100,000s) |

