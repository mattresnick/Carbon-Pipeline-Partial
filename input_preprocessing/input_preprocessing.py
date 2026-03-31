import numpy as np

from sklearn.preprocessing import normalize
from sklearn.preprocessing import StandardScaler

class InputPreprocessing:
    
    def __init__(
            self,
            norm_type='standardscaler',
            target_labels=None, 
            ecoregion_label=None,
            ):
        '''
        Preprocessing for training and inference, and allows for ecoregion
        one-hot encoding.

        Parameters
        ----------
        norm_type : str, optional
            Normalization function, one of "normalize" or "standardscaler". 
            The default is 'standardscaler'.
        target_labels : list, optional
            List of target label names in the data. Should have a value for training 
            and None during prediction. The default is None.
        ecoregion_label : str, optional
            Ecoregion label name in the data. This should only not be None when it 
            is desired to have a one-hot ecoregion vector concatenated with the 
            data. The default is None.

        '''
        self.norm_type = norm_type
        self.target_labels = target_labels
        self.ecoregion_label = ecoregion_label
        self.set_norm()
    
    def set_norm(self):
        if self.norm_type=='normalize':
            self.normalizer = lambda data: normalize(data)
        elif self.norm_type=='standardscaler':
            self.normalizer = lambda data: StandardScaler().fit_transform(data)
    
    def format_input_preproc(
            self,
            in_data,
            ):
        
        # Multi-model prediction.
        if self.ecoregion_label is None and self.target_labels is None:
            return self.multi_pred(in_data)
        
        # Single-model prediction.
        if self.ecoregion_label is not None and self.target_labels is None:
            return self.single_pred(in_data)
        
        # Single-model training.
        if self.ecoregion_label is not None and self.target_labels is not None:
            return self.single_train(in_data)
        
        # Multi-model training.
        if self.ecoregion_label is None and self.target_labels is not None:
            return self.multi_train(in_data)
    


class DfPreprocessingToNp(InputPreprocessing):
    '''
    Preprocessing on pandas DataFrame.

    Parameters
    ----------
    norm_type : str, optional
        Normalization function, one of "normalize" or "standardscaler". 
        The default is 'standardscaler'.
    target_labels : list, optional
        List of target label names in the data. Should have a value for training 
        and None during prediction. The default is None.
    ecoregion_label : str, optional
        Ecoregion label name in the data. This should only not be None when it 
        is desired to have a one-hot ecoregion vector concatenated with the 
        data. The default is None.

    '''
    
    # Creates one-hot vector for ecoregions.
    def eco_onehot(self, df):
        ecoregions = df[[self.ecoregion_label]].to_numpy()
        
        n_reg=len(np.unique(ecoregions))
        
        ecoregions_OH = []
        for j in ecoregions:
            ecoregions_OH.append(np.array([0 if i!=j else 1 for i in range(n_reg)]))
        ecoregions_OH = np.array(ecoregions_OH)
        
        return ecoregions_OH
    
    # One-hots ecoregion, normalizes data, and concatenates them.
    def make_data_and_onehot(self, data):
        ecoregions_OH = self.eco_onehot(data)
        
        data = data.loc[:, data.columns != self.ecoregion_label].to_numpy()
        data = self.normalizer(data)
        data = np.concatenate((data, ecoregions_OH), axis=-1)
        
        return data
    
    # Splits input into data and normalized targets.
    def split_data_targets(self, df):
        targets = df.loc[:, df.columns in self.target_labels].to_numpy()
        targets = self.normalizer(targets)
        data = df.loc[:, df.columns not in self.target_labels]
        
        return data, targets
    
    # Normalizes input dataframe.
    def multi_pred(self, df):
        return self.normalizer(df.to_numpy())
    
    # Normalizes, formats input dataframe.
    def single_pred(self, df):
        data = self.make_data_and_onehot(df)
        return data
    
    # Splits, normalizes data and targets and formats data.
    def single_train(self, df):
        data, targets = self.split_data_targets(df)
        data = self.make_data_and_onehot(data)
        return data, targets
    
    # Splits, normalizes data and targets.
    def multi_train(self, df):
        data, targets = self.split_data_targets(df)
        data = self.normalizer(data.to_numpy())
        return data, targets
    

class DfPreprocessingToDf(DfPreprocessingToNp):
    '''
    Preprocessing on pandas DataFrame which returns DataFrames.
    '''
    
    # One-hots ecoregion, normalizes data, and concatenates them.
    def make_data_and_onehot(self, data):
        ecoregions_OH = self.eco_onehot(data)
        
        data = data.loc[:, data.columns != self.ecoregion_label]
        data = self.normalizer(data)
        
        for ind in range(ecoregions_OH.shape[1]):
            data[f'ECO_{ind}'] = ecoregions_OH[:,ind]
        
        return data
    
    # Splits input into data and normalized targets.
    def split_data_targets(self, df):
        targets = df.loc[:, df.columns in self.target_labels]
        targets = self.normalizer(targets)
        data = df.loc[:, df.columns not in self.target_labels]
        
        return data, targets
    
    # Normalizes input dataframe.
    def multi_pred(self, df):
        return self.normalizer(df)
    
    # Splits, normalizes data and targets.
    def multi_train(self, df):
        data, targets = self.split_data_targets(df)
        data = self.normalizer(data)
        return data, targets


class NpPreprocessing(InputPreprocessing):
    
    '''
    Preprocessing on numpy array.

    Parameters
    ----------
    norm_type : str, optional
        Normalization function, one of "normalize" or "standardscaler". 
        The default is 'standardscaler'.
    target_labels : list, optional
        List of target column indices in the data. Should have a value for training 
        and None during prediction. The default is None.
    ecoregion_label : str, optional
        Ecoregion column index in the data. This should only not be None when it 
        is desired to have a one-hot ecoregion vector concatenated with the 
        data. The default is None.

    '''
    
    # Slices out columns in arr either within ind_list or outside of it.
    def col_slice(self, arr, ind_list, within=True):
        if within:
            col_list = [i for i in range(arr.shape[1]) if i in ind_list]
        else:
            col_list = [i for i in range(arr.shape[1]) if i not in ind_list]
        return arr[:,col_list]
    
    # Creates one-hot vector for ecoregions.
    def eco_onehot(self, arr):
        ecoregions = arr[:,self.ecoregion_label]
        n_reg=len(np.unique(ecoregions))
        
        ecoregions_OH = []
        for j in ecoregions:
            ecoregions_OH.append(np.array([0 if i!=j else 1 for i in range(n_reg)]))
        ecoregions_OH = np.array(ecoregions_OH)
        
        return ecoregions_OH
    
    # One-hots ecoregion, normalizes data, and concatenates them.
    def make_data_and_onehot(self, data):
        ecoregions_OH = self.eco_onehot(data)
        
        data = self.col_slice(data, [self.ecoregion_label], within=False)
        data = self.normalizer(data)
        data = np.concatenate((data, ecoregions_OH), axis=-1)
        
        return data
    
    # Splits input into data and normalized targets.
    def split_data_targets(self, arr):
        targets = self.col_slice(arr, self.target_labels, within=True)
        targets = self.normalizer(targets)
        
        data = self.col_slice(arr, self.target_labels, within=False)
        return data, targets
    
    # Normalizes input array.
    def multi_pred(self, arr):
        return self.normalizer(arr)
    
    # Normalizes, formats input array.
    def single_pred(self, arr):
        data = self.make_data_and_onehot(arr)
        return data
    
    # Splits, normalizes data and targets and formats data.
    def single_train(self, arr):
        data, targets = self.split_data_targets(arr)
        data = self.make_data_and_onehot(data)
        return data, targets
    
    # Splits, normalizes data and targets.
    def multi_train(self, arr):
        data, targets = self.split_data_targets(arr)
        data = self.normalizer(data)
        return data, targets




class RayDataPreprocessing(InputPreprocessing):
    
    pass
    






