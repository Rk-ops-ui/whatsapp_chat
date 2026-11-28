import re
import pandas as pd

def preprocess(data):
    # Primary WhatsApp iOS pattern with AM/PM (non-capturing group so findall returns full date string)
    pattern = r'\[\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}:\d{2}\s?(?:AM|PM|am|pm|\:AM|\:PM)\]'

    messages = re.split(pattern, data)[1:]
    dates = re.findall(pattern, data)

    # Fallback for chats without seconds or without brackets (e.g. Android export format)
    if not messages or not dates:
        fallback_pattern = r'\[\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}\s?(?:AM|PM|am|pm)?\]'
        messages = re.split(fallback_pattern, data)[1:]
        dates = re.findall(fallback_pattern, data)

    if not messages or not dates:
        fallback_pattern = r'\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?::\d{2})?\s?(?:AM|PM|am|pm)?\s?-\s'
        messages = re.split(fallback_pattern, data)[1:]
        dates = re.findall(fallback_pattern, data)

    df = pd.DataFrame({'user_message': messages, 'message_date': dates})

    # Clean date strings and convert to datetime type
    clean_dates = df['message_date'].astype(str).str.strip('[] -')
    try:
        df['message_date'] = pd.to_datetime(clean_dates, format='%d/%m/%Y, %I:%M:%S %p')
    except Exception:
        try:
            df['message_date'] = pd.to_datetime(clean_dates, format='%m/%d/%y, %I:%M:%S %p')
        except Exception:
            try:
                df['message_date'] = pd.to_datetime(clean_dates, format='%d/%m/%Y, %H:%M:%S')
            except Exception:
                df['message_date'] = pd.to_datetime(clean_dates, format='mixed', errors='coerce')

    df.rename(columns={'message_date': 'date'}, inplace=True)

    users = []
    messages = []
    for message in df['user_message']:
        entry = re.split(r'([\w\W]+?):\s', message)
        if entry[1:]:  # user name
            users.append(entry[1].strip())
            messages.append(" ".join(entry[2:]).strip())
        else:
            users.append('group_notification')
            messages.append(entry[0].strip())

    df['user'] = users
    df['message'] = messages
    df.drop(columns=['user_message'], inplace=True)

    df['only_date'] = df['date'].dt.date
    df['year'] = df['date'].dt.year
    df['month_num'] = df['date'].dt.month
    df['month'] = df['date'].dt.month_name()
    df['day'] = df['date'].dt.day
    df['day_name'] = df['date'].dt.day_name()
    df['hour'] = df['date'].dt.hour
    df['minute'] = df['date'].dt.minute

    period = []
    for hour in df['hour']:
        if pd.isna(hour):
            period.append('00-1')
        elif int(hour) == 23:
            period.append(str(int(hour)) + "-" + str('00'))
        elif int(hour) == 0:
            period.append(str('00') + "-" + str(int(hour) + 1))
        else:
            period.append(str(int(hour)) + "-" + str(int(hour) + 1))

    df['period'] = period

    return df

if __name__ == '__main__':
    with open('chat.txt', 'r', encoding='utf-8') as f:
        data = f.read()
    df = preprocess(data)
    print("Preprocessing completed successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("\nUser message counts:")
    print(df['user'].value_counts())
    try:
        df.to_csv('cleaned_chat.csv', index=False)
        print("Saved cleaned_chat.csv")
    except Exception as e:
        print(f"Note: Could not save CSV ({e})")
