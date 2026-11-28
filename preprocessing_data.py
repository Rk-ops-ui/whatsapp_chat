import re
import pandas as pd
import emoji

def preprocess(data):
    # Normalize narrow no-break space (common in WhatsApp text exports)
    data = data.replace('\u202f', ' ')

    # Regular expression supporting 12-hour/24-hour, Android and iOS chat exports
    pattern = r'(?:\[)?\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?::\d{2})?\s?(?:AM|PM|am|pm|am}|pm)?(?:\])?(?:\s-\s|\s)'

    messages = re.split(pattern, data)[1:]
    dates = re.findall(pattern, data)

    # Fallback if primary pattern didn't match
    if not messages or not dates:
        fallback_pattern = r'\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}\s?(?:AM|PM|am|pm|am}|pm)?\s?'
        messages = re.split(fallback_pattern, data)[1:]
        dates = re.findall(fallback_pattern, data)

    df = pd.DataFrame({'user_message': messages, 'message_date': dates})
    
    # convert message_date type
    df['message_date'] = pd.to_datetime(
        df['message_date'].astype(str).str.strip('[] -'),
        format='mixed',
        dayfirst=True,
        errors='coerce'
    )

    df.rename(columns={'message_date': 'date'}, inplace=True)

    users = []
    messages = []
    for message in df['user_message']:
        clean_m = re.sub(r'^[-\s]+', '', message)
        entry = re.split(r'([\w\W]+?):\s', clean_m, maxsplit=1)
        if len(entry) > 1 and entry[1].strip():
            users.append(entry[1].strip())
            messages.append(" ".join(entry[2:]).strip())
        else:
            users.append('group_notification')
            messages.append(entry[0].strip())

    df['user'] = users
    df['message'] = messages
    df.drop(columns=['user_message'], inplace=True)

    # Core date & time features
    df['only_date'] = df['date'].dt.date
    df['year'] = df['date'].dt.year
    df['month_num'] = df['date'].dt.month
    df['month'] = df['date'].dt.month_name()
    df['day'] = df['date'].dt.day
    df['day_name'] = df['date'].dt.day_name()
    df['hour'] = df['date'].dt.hour
    df['minute'] = df['date'].dt.minute
    df['second'] = df['date'].dt.second

    # Period feature (24 hourly intervals)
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

    # Project feature engineering additions
    df['is_weekend'] = df['day_name'].isin(['Saturday', 'Sunday']).astype(int)
    df['msg_length'] = df['message'].astype(str).str.len().fillna(0).astype(int)
    df['word_count'] = df['message'].astype(str).str.split().str.len().fillna(0).astype(int)
    df['has_media'] = df['message'].astype(str).str.contains(
        r'<media omitted>|<image omitted>|<video omitted>|<audio omitted>|<document omitted>|<sticker omitted>|omitted',
        case=False, na=False
    ).astype(int)

    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    df['has_link'] = df['message'].astype(str).apply(
        lambda x: 1 if url_pattern.search(str(x)) else 0
    ).astype(int)

    try:
        df['has_emoji'] = df['message'].astype(str).apply(
            lambda x: 1 if any(c in emoji.EMOJI_DATA for c in str(x)) else 0
        ).astype(int)
    except Exception:
        emoji_pattern = re.compile(r'[\U00010000-\U0010ffff]', flags=re.UNICODE)
        df['has_emoji'] = df['message'].astype(str).apply(
            lambda x: 1 if emoji_pattern.search(str(x)) else 0
        ).astype(int)

    return df
