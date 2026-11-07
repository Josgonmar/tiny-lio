import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('tiny_lio_ros')

    config = LaunchConfiguration('config')
    use_sim_time = LaunchConfiguration('use_sim_time')
    rviz = LaunchConfiguration('rviz')

    return LaunchDescription([
        DeclareLaunchArgument(
            'config', default_value=os.path.join(pkg, 'config', 'default.yaml'),
            description='Path to the parameter YAML'),
        DeclareLaunchArgument(
            'use_sim_time', default_value='true',
            description='Use /clock (set true when playing a bag)'),
        DeclareLaunchArgument(
            'rviz', default_value='true', description='Launch RViz'),

        Node(
            package='tiny_lio_ros',
            executable='tiny_lio_node',
            name='tiny_lio_node',
            output='screen',
            parameters=[config, {'use_sim_time': use_sim_time}],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', os.path.join(pkg, 'rviz', 'tiny_lio.rviz')],
            parameters=[{'use_sim_time': use_sim_time}],
            condition=IfCondition(rviz),
        ),
    ])
