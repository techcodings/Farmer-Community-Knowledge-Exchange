
import random, time
class SyntheticCommunity:
    def __init__(self, seed=0, n_locations=10):
        random.seed(seed)
        self.n = n_locations
        self.locations = self._make_locations(n_locations)
    def _make_locations(self, n):
        locs = []
        for i in range(n):
            lat = 20.7 + random.random()*(26.6-20.7)
            lon = 88.0 + random.random()*(92.7-88.0)
            locs.append({'id':i,'name':f'Region {i+1}','lat':lat,'lon':lon})
        return locs
    def random_lat(self):
        return 20.7 + random.random()*(26.6-20.7)
    def random_lon(self):
        return 88.0 + random.random()*(92.7-88.0)
    def get_ndvi_overlays(self):
        overlays = []
        for i in range(6):
            overlays.append({'lat': 20.8 + random.random()*5.6, 'lon': 88.0 + random.random()*4.7, 'radius': 20000 + random.random()*80000, 'color': random.choice(['green','orange','red'])})
        return overlays
