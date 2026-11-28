from setuptools import setup

package_name = 'vision_detect'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/params.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='gjd',
    maintainer_email='gjd@local',
    description='S1 armor detection (lightbar geometry)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'detect_node = vision_detect.detect_node:main',
        ],
    },
)
