import pickle
import pandas as pd

model = pickle.load(open("house_price_model.pkl", "rb"))
cols = ["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup","Latitude","Longitude"]

values = [float(input(f"{c}: ")) for c in cols]
pred = model.predict(pd.DataFrame([values], columns=cols))[0]
print(f"Predicted median house value: ${pred*100000:,.0f}")
