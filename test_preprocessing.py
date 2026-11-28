import re
import pandas as pd

f=open('chat.txt','r',encoding='utf-8')
data=f.read()
data = data.replace('\u202f', ' ')
pattern = r'\[\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}:\d{2}\s(?:AM|PM)\]'
messages=re.split(pattern,data)[1:]
dates=re.findall(pattern,data)

print(f'Messages found: {len(messages)}')
print(f'Dates found: {len(dates)}')

df=pd.DataFrame({'user_messages':messages,'message_date':dates})
df['message_date']=pd.to_datetime(df['message_date'],format='[%m/%d/%y, %I:%M:%S %p]',errors='coerce')
df.rename(columns={'message_date':'date'},inplace=True)

users=[]
msgs=[]
for message in df['user_messages']:
    entry=(re.split(r'([\W\w]+?):\s',message))
    if(entry[1:]):
        users.append(entry[1])
        msgs.append(entry[2].split('\n')[0])
    else:
        users.append('Group-Notification')
        msgs.append(entry[0])

df['user']=users
df['message']=msgs
df.drop(columns={'user_messages'},inplace=True)
df['year']=df['date'].dt.year
df['month']=df['date'].dt.month_name()
df['day']=df['date'].dt.day
df['hour']=df['date'].dt.hour
df['minute']=df['date'].dt.minute
df['second']=df['date'].dt.second
for index, hour in enumerate(df['hour']):
    if hour >= 12:
        df.loc[index, 'AM OR PM'] = 'PM'
    else:
        df.loc[index, 'AM OR PM'] = 'AM'

print(f'\n--- DataFrame Shape: {df.shape} ---')
print(f'\n--- Columns ---')
print(df.columns.tolist())
print(f'\n--- Data Types ---')
print(df.dtypes)
print(f'\n--- First 5 Rows ---')
print(df.head().to_string())
print(f'\n--- Null Values ---')
print(df.isnull().sum())
print(f'\n--- Unique Users ---')
print(df['user'].unique())
print(f'\n--- User Message Counts ---')
print(df['user'].value_counts())

date_min = df['date'].min()
date_max = df['date'].max()
print(f'\n--- Date Range ---')
print(f'From: {date_min} To: {date_max}')

print(f'\n--- Sample Messages ---')
print(df['message'].head(20).to_string())
print(f'\n--- Duplicates ---')
print(f'Duplicate rows: {df.duplicated().sum()}')

media_count = df['message'].str.contains('omitted', case=False, na=False).sum()
print(f'\n--- Messages with media/image omitted ---')
print(f'Media/omitted messages: {media_count}')

empty = df['message'].str.strip().eq('').sum()
print(f'\n--- Empty messages ---')
print(f'Empty messages: {empty}')

gn = df[df['user'] == 'Group-Notification'].shape[0]
print(f'\n--- Group Notifications ---')
print(f'Group notifications: {gn}')

nat_count = df['date'].isna().sum()
print(f'\n--- NaT dates ---')
print(f'NaT dates: {nat_count}')

print(f'\n--- AM OR PM column ---')
print(df['AM OR PM'].value_counts())
