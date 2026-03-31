import numpy as np
import math
import pandas as pd
import json
from time import sleep

import boto3
from boto3.dynamodb.conditions import Attr

from . import s3_read_write as s3rw


class JobHandler:
    
    def __init__(
            self,
            source_uri,
            source_ext,
            verbose=False,
            ):
        self.source_uri=source_uri
        self.source_ext=source_ext
        self.verbose = verbose


class SQSHandler(JobHandler):
    """
    Class for handling job execution via SQS queue, especially when the total 
    execution time could exceed the SQS message retention time limit of 14 days. 
    
    This will create the queue (if it doesn't already exist) as well as a
    parquet file that breaks the tasks into chunks that are loaded into the 
    SQS queue only when the previous chunk of tasks has been completed. Once
    the entire set of messages have been processed, the queue and the chunk
    file will be deleted automatically.
    
    You need only intialize a handler object and then call get_message to
    process the entire set of tasks (one handler object can also be used
    across multiple workers, if using Ray). I recommend calling get_message
    indefinitely from within a while loop and breaking upon receiving None.
    
    If you need to amend the functionality to do something other than process
    individual files (for example, if the messages require more info) then
    inherit this class and overwrite the populate_SQS_queue and get_message
    functions.
    
    Parameters
    ----------
    source_uri : str, required
        URI location of files to be processed.
    source_ext : str, required
        Suffix of source files to filter for (None if no filter is needed).
        Ex: '.vrt', '.txt', etc.
    queue_name : str, required
        Name of the queue in SQS.
    chunk_list_uri : str, required
        URI location of where the chunk list should be stored.
    chunk_size : int, optional
        Number of tasks per chunk. Can be left None if num_chunks is provided.
    num_chunks : int, optional
        Total number of chunks. Can be left None if chunk_size is provided.
    chunk_list_fname : str, optional
        Name of the chunk list parquet file.
    wait_interval : int, optional
        How long a worker should wait (in seconds) to check for a new chunk once
        the previous chunk messages have been depleted.
    wait_time : int, optional
        How long a worker should wait (in seconds) for a new chunk before
        giving up on checking.
    verbose : bool, optional
        Whether or not the process should speak in the console.
    """
    
    def __init__(
            self,
            queue_name,
            chunk_list_uri,
            chunk_size=None, 
            num_chunks=None,
            chunk_list_fname='msg_chunks.parquet',
            wait_interval=5,
            wait_time=600,
            *args,
            **kwargs,
            ):
        
        super(SQSHandler, self).__init__(*args, **kwargs)
        
        self.queue_name=queue_name
        self.chunk_size = chunk_size
        self.num_chunks = num_chunks
        self.chunk_list_fname = chunk_list_fname
        self.wait_interval = wait_interval
        self.wait_time = wait_time
        
        if chunk_list_uri[-1]!='/':chunk_list_uri=f'{chunk_list_uri}/'
        self.chunk_list_uri = chunk_list_uri
        self.chunk_list_path = f'{chunk_list_uri}{self.chunk_list_fname}'
        
        self.df = None
        
        # Initialize queue and chunk list.
        pop = False
        if not self.queue_exists():
            self.create_SQS_queue()
            pop = True
        if not self.chunk_list_exists():
            self.form_chunk_list()
        
        self.set_queue_url()
        
        if pop:
            self.populate_SQS_queue()
    
    # Set queue url once queue exists.
    def set_queue_url(self):
        sqs = boto3.client('sqs',region_name='us-west-2')
        self.queue_url = sqs.get_queue_url(QueueName=self.queue_name)['QueueUrl']
    
    # Check if queue exists for given queue name.
    def queue_exists(self):
        sqs = boto3.resource('sqs',region_name='us-west-2')
        try:
            sqs.get_queue_by_name(QueueName=self.queue_name)
            return True
        except boto3.client('sqs',region_name='us-west-2').exceptions.QueueDoesNotExist:
            if self.verbose: print ('Queue not found.')
            return False
        
    # Check if chunk list exists for given vrt uri.
    def chunk_list_exists(self):
        flist, _ = s3rw.s3_listdir(
            s3_uri=self.chunk_list_uri,
            return_format='basenames'
            )
        if self.chunk_list_fname in flist:
            return True
        else:
            return False
    
    # Set num_chunks from chunk_size.
    def set_num_chunks(self, n_files):
        msg = 'One of chunk_size or num_chunks must be provided.'
        assert self.chunk_size is not None, msg
        self.num_chunks = int(math.ceil(n_files/self.chunk_size))
    
    # Creates SQS queue in AWS.
    def create_SQS_queue(self):
        sqs = boto3.resource('sqs',region_name='us-west-2')
        sqs.create_queue(
            QueueName=self.queue_name,
            Attributes={
                'MessageRetentionPeriod':'1209600'
                }
            )
    
    # Get messages in queue, even if delayed or invisible.
    def get_total_queue_msgs(self, only_visible=False):
        if not self.queue_exists():
            return 0
        
        sqs = boto3.resource('sqs',region_name='us-west-2')
        queue = sqs.Queue(self.queue_url)
        attr = queue.attributes
        
        n_msgs = attr['ApproximateNumberOfMessages']
        n_delayed_msgs = attr['ApproximateNumberOfMessagesDelayed']
        n_invisible_msgs = attr['ApproximateNumberOfMessagesNotVisible']
        
        total_msgs = n_msgs 
        
        if not only_visible:
            total_msgs = total_msgs + n_delayed_msgs + n_invisible_msgs
        
        return total_msgs
    
    # Creates the chunk list parquet file in S3.
    def form_chunk_list(self):
        all_files, _ = s3rw.s3_listdir(
                                s3_uri=self.source_uri,
                                ext_filter=self.source_ext,
                                return_format='basenames',
                                )
        all_files = [f'{self.source_uri}{f}' for f in all_files]
        
        if self.num_chunks is None:
            self.set_num_chunks(len(all_files))
            
        chunked_flist = np.array_split(all_files, self.num_chunks)
        
        chunk_dict = {'index':list(range(self.num_chunks)),
                      'chunk':chunked_flist,
                      'complete':[0 for i in range(self.num_chunks)]}
        
        s3rw.write_parquet_s3(
                data_dict=chunk_dict, 
                s3_uri=self.chunk_list_path,
                write_info='writing chunk lists to parquet',
                source_path=self.source_uri,
                )
    
    # Set the chunk to complete in the chunk list file in S3. 
    def update_chunk_list(self):
        self.df.at[self.selection['index'], 'complete']=1
        s3rw.write_parquet_s3(
                data_dict=self.df, 
                s3_uri=self.chunk_list_path,
                write_info='overwriting chunk list to update completed chunk',
                source_path=self.source_uri,
                )
    
    # Fill the queue with messages from the next chunk.
    def populate_SQS_queue(self):
        if self.verbose: print ('Attempting to populate queue.')
        sqs = boto3.client('sqs',region_name='us-west-2')
        
        # Read in full chunk list.
        self.df = pd.read_parquet(self.chunk_list_path)
        
        # All chunks finished.
        if self.df['complete'].min()==1:
            return False
        
        # Get all uncomplete chunks and select the first one.
        min_list = self.df[self.df['complete'] == self.df['complete'].min()]
        self.selection = min_list.iloc[0]
        
        # Load the paths from this chunk into the queue.
        for uri in self.selection['chunk']:
            sqs.send_message(
                QueueUrl=self.queue_url, 
                MessageBody=json.dumps({
                "tile_vrt_uri": uri
                })
                )
        
        return True
    
    # Request one message from queue.
    def message_request(self, sqs_client, leave_vis=False):
        vis_timeout = 10
        if leave_vis: vis_timeout=0
        
        response = sqs_client.receive_message(
                    QueueUrl=self.queue_url, 
                    MaxNumberOfMessages=1,
                    WaitTimeSeconds=10,
                    VisibilityTimeout=vis_timeout,
                    )
        messages = response.get("Messages", [])
        return messages
    
    # Get message info and remove message from queue.
    def read_and_delete(self, sqs, msg):
        body = json.loads(msg['Body'])
        
        sqs.delete_message(
            QueueUrl=self.queue_url, 
            ReceiptHandle=msg['ReceiptHandle']
            )
        
        return body
    
    # Delete queue from SQS and chunk list file from S3.
    def cleanup(self, sqs):
        while self.get_total_queue_msgs>0:
            if self.verbose: print ('Waiting for queue to empty.')
            sleep(1)
        
        # Delete SQS queue.
        if self.queue_exists():
            if self.verbose: print ('Deleting queue.')
            sqs.delete_queue(QueueUrl=self.queue_url)
        
        # Delete chunks file.
        if self.chunk_list_exists():
            if self.verbose: print ('Deleting chunk list.')
            s3_client = boto3.client('s3', region_name='us-west-2')
            bucket, key = s3rw.parse_uri(self.chunk_list_path)
            s3_client.delete_object(
                Bucket=bucket,
                Key=key,
                )
    
    def get_message(self):
        """
        Obtain a single message and load a new chunk if needed. If the jobs are 
        being performed via multiple workers, they'll wait for a new chunk to
        populate the queue as another worker performs the populating.
        
        Returns
        -------
        message body (str) or None
            The message body is returned unless all chunks are depleted, in which
            case None is returned.
        """
        sqs = boto3.client('sqs',region_name='us-west-2')
        
        if not self.queue_exists():
            return None
        
        msgs = self.message_request(sqs)
        
        # Queue is empty, wait for another worker to repopulate.
        wait_count=0
        while len(msgs)==0 and wait_count<self.wait_time:
            sleep(self.wait_interval)
            wait_count+=self.wait_interval
            if not self.queue_exists():
                return None
            msgs = self.message_request(sqs)
        if wait_count>=self.wait_time:
            if self.verbose: print ('Waited too long for queue to repopulate.')
            return None
        
        body = self.read_and_delete(sqs, msgs[0])
        
        # Zero messages visible in queue indicates that we need to repopulate with new chunk.
        if len(self.message_request(sqs, leave_vis=True))==0:
        
            # Update the chunk list after the previous chunk is done.
            if self.df is not None:
                self.update_chunk_list()
            
            chunks_left = self.populate_SQS_queue()
            
            # Out of chunks to process.
            if not chunks_left:
                if self.verbose: print ('Chunks depleted, waiting for empty queue.')
                self.cleanup(sqs)
                return None
        
            # New chunk loaded into queue, so request messages again.
            else:
                msgs = self.message_request(sqs)
                body = self.read_and_delete(sqs, msgs[0])
                return body['tile_vrt_uri']
    
        else:
            return body['tile_vrt_uri']



class FileHandler(JobHandler):
    """
    Class for handling job execution directly from a location in S3. Uses a
    separate database to keep track of which files have already been processed.
    
    Parameters
    ----------
    source_uri : str, required
        URI location of files to be processed.
    source_ext : str, required
        Suffix of source files to filter for (None if no filter is needed).
        Ex: '.vrt', '.txt', etc.
    verbose : bool, optional
        Whether or not the process should speak in the console.
    """
    
    def __init__(
            self,
            *args,
            **kwargs,
            ):
        
        super(FileHandler, self).__init__(*args, **kwargs)
        
        # Initialize progress database.
        if not self.progdb_exists():
            if self.verbose: print ("Progress DB doesn't exist, creating it now.")
            self.create_progdb()
            if self.verbose: print ("Progress DB created.")
    
    def progdb_exists(self):
        pass
    
    def create_progdb(self):
        pass
    
    # Add file (with in-progress status) to database.
    def add_to_progdb(self, file):
        pass
    
    # Update file status to completed after processing is complete.
    def update_progdb(self, file):
        pass
    
    # Should be called from a loop in regular time intervals by workers until 
    # True is returned.
    def db_cleanup(self):
        pass
    
    def file_in_progdb(self, file):
        pass
    
    def get_next_file(self):
        
        all_files, _ = s3rw.s3_listdir(
            s3_uri=self.source_uri,
            ext_filter=self.source_ext,
            return_format='basenames',
            )
        
        for ind, file in enumerate(all_files):
            if not self.file_in_progdb(file):
                self.add_to_progdb(file)
                return file, ind
        
        return None, None
    
    
    
class FileHandlerPQ(FileHandler):
    """
    Class for handling job execution directly from a location in S3, where
    separate progress database is a parquet file in S3.
    
    Parameters
    ----------
    pq_uri : str, required
        URI location of parquet progress database.
    pq_fname : str, required
        Filename of parquet progress database.
    source_uri : str, required
        URI location of files to be processed.
    source_ext : str, required
        Suffix of source files to filter for (None if no filter is needed).
        Ex: '.vrt', '.txt', etc.
    verbose : bool, optional
        Whether or not the process should speak in the console.
    """
    
    def __init__(
            self,
            pq_uri,
            pq_fname,
            *args,
            **kwargs,
            ):
        
        if pq_uri[-1]!='/':pq_uri=f'{pq_uri}/'
        self.pq_uri = pq_uri
        self.pq_fname = pq_fname
        self.pq_path = f'{pq_uri}{self.pq_fname}'
        
        super(FileHandlerPQ, self).__init__(*args, **kwargs)
    
    def progdb_exists(self):
        flist, _ = s3rw.s3_listdir(
            s3_uri=self.pq_uri,
            return_format='basenames'
            )
        if self.pq_fname in flist:
            return True
        else:
            return False
    
    def create_progdb(self):
        data_dict = {'file':[''],
                     'status':[2]}
        
        s3rw.write_parquet_s3(
                data_dict=data_dict, 
                s3_uri=self.pq_path,
                write_info='creating parquet progress database',
                source_path=self.source_uri,
                )
    
    def add_to_progdb(self, file):
        df = pd.read_parquet(self.pq_path)
        df = df.append({'file':file, 'status':1}, 
                       ignore_index = True)
        
        s3rw.write_parquet_s3(
                data_dict=df, 
                s3_uri=self.pq_path,
                write_info='adding in-progress file to pq database',
                source_path=self.source_uri,
                )
    
    def update_progdb(self, file):
        df = pd.read_parquet(self.pq_path)
        
        selection=df.index[df['file']==file].tolist()[0]
        df.at[selection, 'status']=2
        
        s3rw.write_parquet_s3(
                data_dict=df, 
                s3_uri=self.pq_path,
                write_info='adding in-progress file to pq database',
                source_path=self.source_uri,
                )
    
    def db_cleanup(self):
        if not self.progdb_exists():
            return True
        
        df = pd.read_parquet(self.pq_path)
        if all(df['status'].values==2):
            if self.verbose: print ('All files processed, removing progress database.')
            s3_client = boto3.client('s3', region_name='us-west-2')
            bucket, key = s3rw.parse_uri(self.pq_path)
            s3_client.delete_object(
                Bucket=bucket,
                Key=key,
                )
            return True
        else:
            if self.verbose: print ('File processing incomplete, keeping database.')
            return False
    
    def file_in_progdb(self, file):
        df = pd.read_parquet(self.pq_path)
        return file in df['files'].values
    
    
class FileHandlerDynamo(FileHandler):
    """
    Class for handling job execution directly from a location in S3, where
    separate progress database is a Dynamo NoSQL database.
    
    Parameters
    ----------
    ddb_name : str, required
        Name of dynamo progress database.
    source_uri : str, required
        URI location of files to be processed.
    source_ext : str, required
        Suffix of source files to filter for (None if no filter is needed).
        Ex: '.vrt', '.txt', etc.
    verbose : bool, optional
        Whether or not the process should speak in the console.
    """
    
    def __init__(
            self,
            ddb_name,
            *args,
            **kwargs,
            ):
        
        self.ddb_name = ddb_name
        
        super(FileHandlerDynamo, self).__init__(*args, **kwargs)
    
    def progdb_exists(self):
        db_client = boto3.client('dynamodb',region_name='us-west-2')
        
        try:
            db_client.describe_table(TableName=self.ddb_name)
            return True
        except db_client.exceptions.ResourceNotFoundException:
            if self.verbose: print ('Table not found.')
            return False
    
    def create_progdb(self):
        db_client = boto3.client('dynamodb',region_name='us-west-2')
        db_client.create_table(
            AttributeDefinitions=[
                {
                    'AttributeName': 'file',
                    'AttributeType': 'S'
                },
            ],
            TableName=self.ddb_name,
            KeySchema=[
                {
                    'AttributeName': 'file',
                    'KeyType': 'HASH'
                },
            ],
            BillingMode='PAY_PER_REQUEST',
            # ProvisionedThroughput={
            #     'ReadCapacityUnits':40000,
            #     'WriteCapacityUnits':40000
            #     },
            )
        
        waiter = db_client.get_waiter('table_exists')
        waiter.wait(
            TableName=self.ddb_name,
            WaiterConfig={
                'Delay': 10,
                'MaxAttempts': 25
            }
        )
    
    def add_to_progdb(self, file):
        db_client = boto3.client('dynamodb',region_name='us-west-2')
        db_client.put_item(
            TableName=self.ddb_name,
            Item={
                'file':{'S':file},
                'status':{'N':'1'}
                }
            )
    
    def update_progdb(self, file, code=2):
        db_client = boto3.client('dynamodb',region_name='us-west-2')
        db_client.update_item(
            TableName=self.ddb_name,
            Key={
                'file':{'S':file}
                },
            AttributeUpdates={
                'status':{'Value':{'N':f'{str(code)}'},
                          'Action':'PUT'}
                },
            )
    
    def db_processing_check(self):
        if not self.progdb_exists():
            return True
        
        dynamodb = boto3.resource('dynamodb',region_name='us-west-2')
        table = dynamodb.Table(self.ddb_name)
        
        response = table.scan(FilterExpression=Attr("status").eq(1))
        
        if 'Items' in response:
            return len(response['Items'])==0
        else:
            return True
        
    
    def purge_active(self):
        if not self.progdb_exists():
            return True
        
        dynamodb = boto3.resource('dynamodb',region_name='us-west-2')
        table = dynamodb.Table(self.ddb_name)
        
        response = table.scan(FilterExpression=Attr("status").eq(1))
        
        if 'Items' in response:
            for item in response['Items']:
                file = item['file']
                table.delete_item(Key={'file':file})
    
    def db_cleanup(self):
        if not self.progdb_exists():
            return True
        
        dynamodb = boto3.resource('dynamodb',region_name='us-west-2')
        table = dynamodb.Table(self.ddb_name)
        
        response = table.scan(FilterExpression=Attr("status").eq(1))
        '''
        response = table.scan(
            {
             "FilterExpression": "#status = :status",
             "ExpressionAttributeNames": {"#status":"status"},
             "ExpressionAttributeValues": {":status": {"N": '1'}}
             }
            )
        '''
        # Will items simply not exist or will len==0?
        if not 'Items' in response:
            if self.verbose: print ('All files processed, removing progress database.')
            db_client = boto3.client('dynamodb',region_name='us-west-2')
            db_client.delete_table(TableName=self.ddb_name)
            return True
        else:
            if self.verbose: print ('File processing incomplete, keeping database.')
            return False
    
    def file_in_progdb(self, file):
        db_client = boto3.client('dynamodb',region_name='us-west-2')
        response = db_client.get_item(
            TableName=self.ddb_name,
            Key={
            'file': {'S': file},
            }
            )
        
        return 'Item' in response






    