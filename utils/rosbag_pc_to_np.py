import rosbag
import numpy as np
import sensor_msgs.point_cloud2 as pc2

bag = rosbag.Bag('/home/niedzial/bags/starling_all_topics_dense_map.bag')

# Iterate messages on your point cloud topic
for topic, msg, t in bag.read_messages(topics=['/starling1/mpa/tof_pc']):
    # Convert PointCloud2 to a list of points
    points = []
    for p in pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True):
        if np.isfinite(p[0]) and np.isfinite(p[1]) and np.isfinite(p[2]):
            points.append(p)

    arr = np.array(points)

    # Save as .npy
    np.save('pointcloud.npy', arr)
    print(f'Saved {arr.shape} point cloud to pointcloud npy')
    break  # stop after first message

bag.close()
