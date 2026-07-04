import os
import json

def get_next_file_number(folder_path,name,type = '.png'):
    files = os.listdir(folder_path)
    file_numbers = [int(file.split('.')[0][len(name):]) for file in files if file.startswith(name) and file.endswith(type)]
    if file_numbers:
        if len(file_numbers)>max(file_numbers):
            return len(file_numbers)
        else:
            return max(file_numbers)+1
    else:
        return 0
    
def get_max_file_number(folder_path,name,type = '.png'):
    files = os.listdir(folder_path)
    file_numbers = [int(file.split('.')[0][len(name):]) for file in files if file.startswith(name) and file.endswith(type)]
    if file_numbers:
        return len(file_numbers)
    else:
        return 0

def write_json(data, filename='output.json'):
    try:
        with open(filename, 'w', encoding='utf-8') as file:
            json.dump(data, file, ensure_ascii=False, indent=4)
        print(f"Data successfully written to {filename}")
    except IOError as e:
        print(f"An error occurred while writing to the file: {e}")


def read_json(filename='output.json'):
    try:
        with open(filename, 'r', encoding='utf-8') as file:
            data = json.load(file)
            return data
    except FileNotFoundError:
        print("File not found.")
        return None
    except json.JSONDecodeError:
        print("Error decoding JSON.")
        return None
    except IOError as e:
        print(f"An error occurred while reading the file: {e}")
        return None

def read_camera_matrix(filename):
    """
    return data,shape,camera_matrix,distort
    """
    data = read_json(filename)
    if data is not None:
        shape = data["shape"]
        camera_matrix = data["cam"]
        distort = data["dis"]
        return data,shape,camera_matrix,distort
    else:
        return None