import numpy as np
import os

import lightgbm as lgb
import sklearn.datasets
import sklearn.metrics
from sklearn.model_selection import train_test_split
from ray import train, tune
from ray.train import Checkpoint
from ray.tune.schedulers import ASHAScheduler
from ray.tune.integration.lightgbm import TuneReportCheckpointCallback, TuneReportCallback
from ray.air.config import RunConfig, ScalingConfig
from ray.data import from_pandas
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tempfile

from .lib import s3_read_write as s3rw
from ..input_preprocessing import input_preprocessing as preproc


class FFNet(nn.Module):
    def __init__(self, input_size, output_size):
        super(FFNet, self).__init__()
        self.fc1 = nn.Linear(input_size, 1024).double()
        self.fc2 = nn.Linear(1024, 2048).double()
        self.fc3 = nn.Linear(2048, 2048).double()
        self.fc4 = nn.Linear(2048, output_size).double()

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.sigmoid(self.fc4(x))
        return x


class FFNet_latlon(nn.Module):
    def __init__(self, input_size, output_size):
        super(FFNet_latlon, self).__init__()
        self.fc1 = nn.Linear(input_size, 1024).double()
        self.fc2 = nn.Linear(1024, 2048).double()
        self.fc3 = nn.Linear(2048, 2048).double()
        self.fc4 = nn.Linear(2048, output_size).double()
        self.fc5 = nn.Linear(output_size+2, output_size).double()

    def forward(self, x, latlon):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = torch.concatenate((x, latlon), axis=1)
        x = F.sigmoid(self.fc5(x))
        return x


# Data Loader
class DataLoaderCustom:
    
    def __init__(self, batch_size, split_ratio):
        self.batch_size = batch_size
        self.split_ratio = split_ratio
        
    def load_data(val=False):
        in_data = 'read n random rows from parquet database, where n=batch size'
        
        data_processor = preproc.DfPreprocessingToNp(
                            norm_type='standardscaler',
                            target_labels=['rh50','rh75','rh90','rh98'], 
                            ecoregion_label='ecoregionCode'
                            )
        
        data, targets = data_processor.format_input_preproc(in_data)


def train_model(config):
    data_loader = DataLoaderCustom(config['batch_size'], config['split_ratio'])
    model = FFNet(config['input_size'], config['output_size'])
    
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=config["lr"], momentum=0.9)
    
    
    for epoch in range(config['n_epochs']):
        
        # Training
        running_loss = 0.0
        epoch_steps = 0
        loss_save = []
        for i, data in enumerate(config['n_batches_train']):
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data_loader.load_data()
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            loss_save.append(loss.item())
            
            
            running_loss += loss.item()
            epoch_steps += 1
            if i % 10 == 9:  
                print(f'Epoch: {epoch+1} - Batch #{i+1} - Loss: {running_loss/epoch_steps}')
                running_loss = 0.0
        
        # Validation
        val_loss = 0.0
        val_steps = 0
        for i, data in enumerate(config['n_batches_val']):
            with torch.no_grad():
                inputs, labels = data_loader.load_data(val=True)
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)

                loss = criterion(outputs, labels)
                val_loss += loss.cpu().numpy()
                val_steps += 1
        
        # Model Checkpointing
        with tempfile.TemporaryDirectory() as temp_checkpoint_dir:
                path = os.path.join(temp_checkpoint_dir, "checkpoint.pt")
                torch.save(
                    (model.state_dict(), optimizer.state_dict()), path
                )
                checkpoint = Checkpoint.from_directory(temp_checkpoint_dir)
                train.report(
                    {"loss": (val_loss / val_steps)},
                    checkpoint=checkpoint,
                )

if __name__()=='__main__':
    
    # --- Direct script run indicates fixed configuration below: --- #
    
    max_num_epochs=1
    gpus_per_trial=1
    num_samples=1
    
    config = {
    'lr':0.01,
    'batch_size':'?',
    'split_ratio':0.8,
    'n_epochs':1,
    'n_batches_train':'64',
    'n_batches_val':'8',
    'input_size':'512',
    'output_size':'512',
    }

    scheduler = ASHAScheduler(
    max_t=max_num_epochs,
    grace_period=1,
    reduction_factor=2)

    tuner = tune.Tuner(
    tune.with_resources(
        tune.with_parameters(train_model),
        resources={"cpu": 2, "gpu": gpus_per_trial}
    ),
    tune_config=tune.TuneConfig(
        metric="loss",
        mode="min",
        scheduler=scheduler,
        num_samples=num_samples,
    ),
    param_space=config,
    )
    results = tuner.fit()

    best_result = results.get_best_result("loss", "min")

    print(f'Best config parameters: \n{best_result.config}')
    print(f'Best val loss: {best_result.metrics["loss"]}')





