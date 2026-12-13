import json
import logging


class ExperimentTracker:
    def __init__(self, save_path: str, filename='experiment_tracker.log'):
        self.logger = logging.getLogger('ExperimentTracker')
        self.logger.setLevel(logging.DEBUG)
        file_handler = logging.FileHandler(save_path + '/' + filename)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        # Add the file handler to the logger
        self.logger.addHandler(file_handler)

        self.save_path = save_path
        self.dictionary = {}
        self.keys_to_log = []

    def track(self, item_name: str, value):
        if item_name not in self.dictionary.keys():
            self.dictionary[item_name] = []
        self.dictionary[item_name].append(value)
        self.keys_to_log.append(item_name)

    def save_to_json(self):
        with open(self.save_path  + '/' + 'logs.json', 'w') as f:
            json.dump(self.dictionary, f, indent=4)
    
    def load_dictionary_from_json(self, path):
        with open(path, 'r') as file:
            self.dictionary = json.load(file)
    
    def log(self):
        message = []
        for key in self.keys_to_log:
            if 'lr' in key:
                message.append(f'{key}: {self.dictionary[key][-1]:0.6e}')
            elif isinstance(self.dictionary[key][-1], float):
                message.append(f'{key}: {self.dictionary[key][-1]:0.4f}')
            else:
                message.append(f'{key}: {self.dictionary[key][-1]}')
        self.logger.info(' | '.join(message))
        self.keys_to_log = []
    
    def write_message(self, message):
        self.logger.info(message)