# Check-in files

The experiments use the public Foursquare New York City and Tokyo check-ins described by Yang et al. Those files are not redistributed here. They contain user identifiers, place identifiers, coordinates, and timestamps.

After you obtain the files from the original source, place the splits used by this code at:

```
data/nyc/NYC_train.csv
data/nyc/NYC_val.csv
data/nyc/NYC_test.csv
data/tky/TKY_train.csv
data/tky/TKY_val.csv
data/tky/TKY_test.csv
```

Each file needs these columns:

```
user_id, POI_id, POI_catid, POI_catid_code, POI_catname, latitude, longitude, timezone, UTC_time, local_time, day_of_week, norm_in_day_time, trajectory_id, norm_day_shift, norm_relative_time
```

The reported counts are New York City 103,941 check-ins, 1,075 users, 5,099 places, and 1,566 test targets; Tokyo 360,820 check-ins, 2,280 users, 7,842 places, and 4,857 test targets. The split is chronological at city level. Every training timestamp precedes validation, and every validation timestamp precedes test. The three files are about 80%, 10%, and 10% of each city. It is not a separate 80/10/10 cut inside each user.

Graph files used only by GETNext are not part of this release.
