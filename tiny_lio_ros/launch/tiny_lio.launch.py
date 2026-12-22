import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def lio_node(context):
    dashboard = IfCondition(LaunchConfiguration('dashboard')).evaluate(context)
    # The dashboard redraws the screen: the "[tiny_lio_node-1]" line prefix would get in the way.
    output_options = {'output_format': '{line}'} if dashboard else {}
    return [Node(
        package='tiny_lio_ros',
        executable='tiny_lio_node',
        name='tiny_lio_node',
        namespace='tiny_lio',
        output='screen',
        parameters=[LaunchConfiguration('config'), {
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'dashboard.enabled': dashboard,
        }],
        **output_options,
    )]


def generate_launch_description():
    pkg = get_package_share_directory('tiny_lio_ros')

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

        DeclareLaunchArgument(
            'dashboard', default_value='false',
            description='Draw the state and the performance of the node in this terminal'),

        OpaqueFunction(function=lio_node),
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', os.path.join(pkg, 'rviz', 'tiny_lio.rviz')],
            parameters=[{'use_sim_time': use_sim_time}],
            condition=IfCondition(rviz),
        ),
    ])
