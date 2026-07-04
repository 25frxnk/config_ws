from setuptools import setup, find_packages

setup(
    name='oongking_utils',
    version='0.3.4', # 0.2.5 update arm&station 7/6/67
    packages=find_packages(include=['oongking_utils']),
    description='A utility package for oongking',
    # long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    author='Thoranin Oonariya',
    author_email='thoranin.oonariya@gmail.com',
    # url='https://github.com/yourusername/mylibrary',
    install_requires=[
        # dependencies, e.g., 'numpy >= 1.11.0', 'pandas'
        'rospy >= 1.16.0',
        'tf >= 1.13.2',
        'numpy >= 1.23.5',
        'cv-bridge >= 1.16.2',
        'open3d >= 0.18.0'
        
    ],
)
