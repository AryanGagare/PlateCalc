from ultralytics import YOLO
from nutrition import nutrition_calculator
 
 
model = YOLO(r"D:\OpenCalc\runs\OpenCalc-3\weights\best.pt")    

results = model.predict(
    source=r"D:\OpenCalc\data\images\train\00000017.jpg",    
    imgsz=640,
    conf=0.25,
    save=True,       
    show=False,      
    project="runs/predict",
    name="exp",
    exist_ok=True
)
 

classes_names=[]


for result in results:
 
    Nutrition_data= nutrition_calculator(result)
    print("Detected: \n")
    total_calories=0

for food in Nutrition_data:

    if "Calories" in Nutrition_data[food]:

        print(f"{food} has {int(Nutrition_data[food]['Calories'])} KCal")
        total_calories += Nutrition_data[food]["Calories"]
    
    else:

        print(f"{food} has {int(Nutrition_data[food]['Energy'])} KCal")
        total_calories += Nutrition_data[food]["Energy"]

print(f"Total Calories in the food is : {int(total_calories)} KCal")