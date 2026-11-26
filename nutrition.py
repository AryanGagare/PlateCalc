from api import Nutrition_fetcher
from huerestics import AVERAGE_WEIGHT,COUNTABLE,NON_COUNTABLE
import numpy as np


def nutrition_calculator(result_data):
    
    classes_name=set()

    for cls in result_data.boxes.cls:

        cls_id = int(cls.item())

        if cls_id != 0:

            classes_name.add(str(result_data.names[cls_id]))

    food_data = Nutrition_fetcher(classes_name)

    inst_area_adder(result_data,food_data)
    countable_food_nutrition_cal(food_data)
    area_food_cal(food_data)

    return food_data

def inst_area_adder(result_data,food_data):
    for cls, mask in zip(result_data.boxes.cls, result_data.masks.data):
         
        cls_id = int(cls.item())

        if cls_id == 0 :

            continue

        name = result_data.names[cls_id]
        area = int(mask.sum().item())     

        if "Area" not in food_data[name]:

            food_data[name]["Area"] = 0
            food_data[name]["Instances"] = 0

        food_data[name]["Area"] += area
        food_data[name]["Instances"] += 1

def countable_food_nutrition_cal(food_data):


    for food in food_data:

        if food in COUNTABLE:

            calories = food_data[food]["Energy"]
            food_data[food]["Calories"] = calories/100 * (AVERAGE_WEIGHT[food]*food_data[food]["Instances"])

def area_food_cal(food_data):

    for food in food_data:

        if food in NON_COUNTABLE:

            pixel_area = 0.0061
            volume_of_food = ( food_data[food]["Area"] * pixel_area ) * (NON_COUNTABLE[food]["height"])
            weight_of_food = volume_of_food*NON_COUNTABLE[food]["density"]
            food_data[food]["weight"]=weight_of_food
            Total_calories= weight_of_food*(food_data[food]["Energy"]/100)
            food_data[food]["Calories"]=Total_calories

