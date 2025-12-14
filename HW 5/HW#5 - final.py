# %%
import pandas as pd
import numpy as np
import math
import random
import mpu
from itertools import permutations
import matplotlib.pyplot as plt


class City:
    def __init__(self, name: str, state: str, lng: float, lat: float):
        self.name = name
        self.state = state
        self.lng = lng
        self.lat = lat

class Tour:
    def __init__(self, cities: list[City], order: list[int], distance_matrix: np.ndarray):
        self.cities = cities
        self.order = order
        self.distance_matrix = distance_matrix

        # represents a tour over a list of cities in a specific order
        # cities: list of City objects
        # order: list of indices; visit order of cities
        # distance_matrix: 2D numpy array of distances between cities


    def describe(self) -> str:
        str0 = "Tour Description:"
        str1 = "-> ".join([f"{self.cities[i].name}, {self.cities[i].state}" for i in self.order])
        str2 = f"Tour length: {self.length():.2f} km" 
        str3 = f"Cities visited: {len(self.order)}"
        return f"{str0}\n{str3}\n{str1}\n{str2}"
    
    def length(self) -> float:
        # compute total length of the tour (distance traveled)
        if self.distance_matrix is None:
            raise ValueError("Distance Matrix not defined")
        else:
            total_length = 0.0
            n = len(self.order)
            for i in range(n):
                city_from = self.order[i]
                city_to = self.order[(i+1) % n]  # wrap around to start
                total_length += self.distance_matrix[city_from][city_to]
            return total_length
        
    def plot_tour(self):
        # visually plot the tour using matplotlib
        
        lats = [self.cities[i].lat for i in self.order] + [self.cities[self.order[0]].lat]
        lngs = [self.cities[i].lng for i in self.order] + [self.cities[self.order[0]].lng]
        
        plt.figure(figsize=(10,6))
        plt.plot(lngs, lats, marker='o')
        
        for i in range(len(self.order)):
            city = self.cities[self.order[i]]
            plt.text(city.lng, city.lat, f"{city.name}, {city.state}", fontsize=9)
        
        plt.title("TSP Tour")
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.grid()
        plt.show()


class TSPCalculator:
    def __init__(self, csv_path = 'uscities.csv',all_cities_df = None):
        self.csv_path = csv_path
        self.all_cities_df: pd.DataFrame | None = None
        self.cities: list[City] = []
        self.distance_matrix: np.ndarray | None = None
    
    def load_data(self):
        df = pd.read_csv(self.csv_path)
        df = df[['city', 'state_id', 'lng', 'lat']]
        self.all_cities_df = df
    def rand_cities(self, n: int, seed: int | None=None) ->list[City]:
        if self.all_cities_df is None:
            self.load_data()

        if n <=0:
            raise ValueError("Number of cities must be positive")
        
        if seed is not None:
            random.seed(seed)
        
        total = len(self.all_cities_df)
        if n > total:
            n = total
        cities: list[City] = []
        random_list = random.sample(range(total), n)
                                    
        for num in random_list:
            row = self.all_cities_df.iloc[num]
            city = City(name=row['city'],
                        state=row['state_id'], 
                        lng=row['lng'], 
                        lat=row['lat'])
            cities.append(city)
        self.cities = cities
        return cities
    def haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        return mpu.haversine_distance((lat1, lng1), (lat2,lng2))
    
    def build_distance_matrix(self):
        n =len(self.cities)
        matrix = np.zeros((n,n),dtype=float)
        for i in range(n):
            for j in range(n):
                if i ==j:
                    matrix[i][j] = 0.0
                else:
                    city1 = self.cities[i]
                    city2 = self.cities[j]
                    dist = TSPCalculator.haversine(city1.lat, city1.lng, city2.lat, city2.lng)
                    matrix[i][j] = dist
        self.distance_matrix = matrix 
        return matrix 


    def tour_builder(self, start_index: int = 0) -> list[int]:
        if self.distance_matrix is None:
            self.build_distance_matrix()
        
        n = len(self.cities)
        if n ==0:
            return []
        
        # Brute-force approach for n < 10

        elif n <= 10:
            unvisited = set(range(n))
            unvisited.remove(start_index)

            D = self.distance_matrix
            best_length = math.inf
            best_order: list[int] = []

            for perm in permutations(unvisited):
                order = [start_index] + list(perm)

                tour_length = 0.0
                for i in range(n):
                    city_from = order[i]
                    city_to = order[(i+1) % n]  # wrap around to start
                    tour_length += D[city_from][city_to]
                if tour_length < best_length:
                    best_length = tour_length
                    best_order = order
            return best_order
        
        # Nearest Neighbor Heuristic for n >= 10
        else:
            unvisited = set(range(n))
            unvisited.remove(start_index)

            current_index = start_index
            new_order = [current_index]
            
            while unvisited:
                next_index = min(
                                unvisited, 
                                key=lambda j: self.distance_matrix[current_index][j]
                                )
                unvisited.remove(next_index)
                new_order.append(next_index)
                current_index = next_index
            return new_order
        

    def local_search(self, initial_order, max_iterations):

        current_order = initial_order.copy()
        current_length = Tour(self.cities, current_order, self.distance_matrix).length()

        for iteration in range(max_iterations):
            a, b = random.sample(range(len(current_order)), 2)
            i,j = min(a,b), max(a,b)
            current_order[i:j+1] = reversed(current_order[i:j+1])
            new_length = Tour(self.cities, current_order, self.distance_matrix).length()
            if new_length < current_length:
                current_length = new_length
            else:
                current_order[i:j+1] = reversed(current_order[i:j+1])
        return current_order




def ask_int(prompt, default):
    while True:
        s = input(prompt).strip()
        if s == "":
            print(f"No input provided. Using default = {default}.")
            return default
        try:
            val = int(s)
        except ValueError:
            print(f"Invalid input, using default = {default}")
            return default
        if val <= 0:
            print(f"Input must be positive integer, using default = {default}")
            return default
        return val
   
        

def __main__():
    n = ask_int("Enter number of cities to visit: ", default=10)
    seed_input = input("Enter random seed (or leave blank): ").strip()
    seed = None
    if seed_input != "":
        try:
            seed = int(seed_input)
        except ValueError:
            print("Invalid seed, proceeding without a seed.")
            seed = None

    TSP = TSPCalculator()
    cities = TSP.rand_cities(int(n), seed)
    if n<=10:
        initial_order = TSP.tour_builder()
        tour = Tour(cities=cities, order=initial_order, distance_matrix=TSP.distance_matrix)
    else:
        initial_order = TSP.tour_builder()
        best_order = TSP.local_search(initial_order, max_iterations=10000)
        tour = Tour(cities=cities, order=best_order, distance_matrix=TSP.distance_matrix)
    print(tour.describe())
    tour.plot_tour()

if __name__ == "__main__":
    __main__()





# %%



