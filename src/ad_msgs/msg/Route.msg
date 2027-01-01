# Where to go: the middle of the lane, as points about 0.5 m apart. A new route restarts the planner.
std_msgs/Header header
float64 speed_limit      # m/s
geometry_msgs/Point[] points
string[] lanes           # with a map: the lanes to follow; two neighbours in a row mean a lane change
float64 goal             # with a map: where to stop, as distance along the last lane
