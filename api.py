import requests

API_key = '26PYWOM6SaIhAtPpcAuL5YEzgKay166nDerWLZw6'
url = "https://api.nal.usda.gov/fdc/v1/foods/search"


def Nutrition_fetcher(query):

    all_items={}
  

    for search in query:

        Nutrition_data={}

   
        params = {
         "api_key": API_key,
         "query": search
        }

        response = requests.get(url, params=params)
 

        data = response.json()

        if data["totalHits"]>0:
            for food in data["foods"]:           

                found = False

                for nutrient in food["foodNutrients"]:

                    if nutrient["nutrientName"] == "Energy":
                        Nutrition_data["Energy"] = nutrient["value"]
                        found = True
                        break

                if found:
                    break    
            
        all_items[search]=Nutrition_data
    
    return all_items