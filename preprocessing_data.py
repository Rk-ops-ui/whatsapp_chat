import re
import pandas as pd
import emoji


def _best_datetime_parse(series, candidate_formats):
    """Pick the datetime parsing strategy that yields the most valid (non-NaT) timestamps."""
    best_parsed = pd.Series(pd.NaT, index=series.index)
    best_count = -1

    for fmt in candidate_formats:
        parsed = pd.to_datetime(series, format=fmt, errors='coerce')
        valid_count = int(parsed.notna().sum())
        if valid_count == len(series):
            return parsed
        if valid_count > best_count:
            best_count = valid_count
            best_parsed = parsed

    for dayfirst in (True, False):
        parsed = pd.to_datetime(series, format='mixed', dayfirst=dayfirst, errors='coerce')
        valid_count = int(parsed.notna().sum())
        if valid_count > best_count:
            best_count = valid_count
            best_parsed = parsed

    return best_parsed


def _parse_with_pattern(data, pattern, date_formats=None, is_bracketed=True, flags=0):
    """Helper to split raw chat text using a timestamp regex pattern."""
    messages = re.split(pattern, data, flags=flags)[1:]
    dates = re.findall(pattern, data, flags=flags)

    if not dates or len(messages) != len(dates):
        return pd.DataFrame()

    df = pd.DataFrame({"user_messages": messages, "message_date": dates})

    clean_dates = df['message_date'].str.strip()
    if is_bracketed:
        # Try user's exact format first; fall back if any row fails to parse (e.g., DD/MM/YY)
        parsed = pd.to_datetime(clean_dates, format='[%m/%d/%y, %I:%M:%S %p]', errors='coerce')
        if parsed.isna().any():
            stripped = (
                clean_dates.str.strip('[] ')
                .str.replace(r'\b([ap])\.m\.', lambda m: m.group(1).upper() + 'M', regex=True, case=False)
                .str.replace(r'(\d)(am|pm)\b', r'\1 \2', regex=True, case=False)
            )
            best_parsed = _best_datetime_parse(stripped, date_formats or [])
            if best_parsed.notna().sum() > parsed.notna().sum():
                parsed = best_parsed
    else:
        stripped = (
            clean_dates.str.replace(r'[\s\-–]+$', '', regex=True)
            .str.replace(r'\b([ap])\.m\.', lambda m: m.group(1).upper() + 'M', regex=True, case=False)
            .str.replace(r'(\d)(am|pm)\b', r'\1 \2', regex=True, case=False)
        )
        parsed = _best_datetime_parse(stripped, date_formats or [])

    df['message_date'] = parsed
    df.rename(columns={"message_date": 'date'}, inplace=True)
    df.dropna(subset=['date'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def preprocess(data=None):
    """
    Preprocesses WhatsApp chat export text.
    Maintains the user's foundational parsing logic for iOS exports and falls
    back cleanly to Android / 24-hour / DD-MM / dot / dash / a.m.-p.m. exports.
    """
    if data is None:
        with open('chat.txt', 'r', encoding='utf-8') as f:
            data = f.read()

    # Normalize invisible Unicode spaces/marks, BOM & line endings
    data = (
        data.lstrip('\ufeff')
        .replace('\u202f', ' ')
        .replace('\xa0', ' ')
        .replace('\u200e', '')
        .replace('\u200f', '')
        .replace('\u200b', '')
        .replace('\r\n', '\n')
        .replace('\r', '\n')
    )

    # 1. User's exact original pattern (iOS [M/D/YY, H:MM:SS AM/PM])
    pattern = r'\[\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}:\d{2}\s(?:AM|PM)\]'
    df = _parse_with_pattern(
        data,
        pattern,
        date_formats=[
            '%m/%d/%y, %I:%M:%S %p',
            '%d/%m/%y, %I:%M:%S %p',
            '%m/%d/%Y, %I:%M:%S %p',
            '%d/%m/%Y, %I:%M:%S %p',
        ],
        is_bracketed=True,
    )

    # 2. Universal fallback patterns for all WhatsApp export variants
    if df.empty:
        date_part = r'\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}'
        time_part = r'\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:AM|PM|am|pm|a\.m\.|p\.m\.))?'
        fallback_patterns = [
            # Any bracketed WhatsApp timestamp: [date, time] or [date time]
            (
                rf'^\s*\[{date_part},?\s+{time_part}\]',
                [
                    '%d/%m/%y, %I:%M:%S %p', '%m/%d/%y, %I:%M:%S %p',
                    '%d/%m/%Y, %I:%M:%S %p', '%m/%d/%Y, %I:%M:%S %p',
                    '%d/%m/%y, %I:%M %p', '%m/%d/%y, %I:%M %p',
                    '%d/%m/%Y, %I:%M %p', '%m/%d/%Y, %I:%M %p',
                    '%d/%m/%y, %H:%M:%S', '%d/%m/%Y, %H:%M:%S',
                    '%d/%m/%y, %H:%M', '%d/%m/%Y, %H:%M',
                ],
                True,
                re.MULTILINE,
            ),
            # Any Android / unbracketed timestamp with dash/en-dash: date, time -
            (
                rf'^\s*{date_part},?\s+{time_part}\s*[-–]\s*',
                [
                    '%d/%m/%Y, %I:%M %p', '%m/%d/%Y, %I:%M %p',
                    '%d/%m/%y, %I:%M %p', '%m/%d/%y, %I:%M %p',
                    '%d/%m/%Y, %I:%M:%S %p', '%m/%d/%Y, %I:%M:%S %p',
                    '%d/%m/%Y, %H:%M', '%d/%m/%y, %H:%M',
                    '%d/%m/%Y, %H:%M:%S', '%d/%m/%y, %H:%M:%S',
                    '%d-%m-%Y, %H:%M', '%d.%m.%Y, %H:%M',
                    '%Y-%m-%d, %H:%M:%S', '%Y-%m-%d, %H:%M',
                ],
                False,
                re.MULTILINE,
            ),
        ]
        for fb_pattern, fb_formats, bracketed, fb_flags in fallback_patterns:
            df = _parse_with_pattern(data, fb_pattern, fb_formats, is_bracketed=bracketed, flags=fb_flags)
            if not df.empty:
                break

    if df.empty:
        return pd.DataFrame(columns=[
            'date', 'user', 'message', 'year', 'month', 'day', 'hour',
            'minute', 'second', 'period', 'month_num', 'day_name',
            'msg_length', 'word_count', 'has_media', 'has_link',
            'has_emoji', 'is_weekend'
        ])

    users = []
    messages_extracted = []
    for message in df['user_messages']:
        entry = re.split(r'([\W\w]+?):\s', message)
        if entry[1:]:
            users.append(entry[1])
            messages_extracted.append(entry[2].split('\n')[0])
        else:
            users.append('Group-Notification')
            messages_extracted.append(entry[0])

    df['user'] = users
    df['message'] = messages_extracted
    df.drop(columns={'user_messages'}, inplace=True)
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month_name()
    df['day'] = df['date'].dt.day
    df['hour'] = df['date'].dt.hour
    df['minute'] = df['date'].dt.minute
    df['second'] = df['date'].dt.second
    # for index, hour in enumerate(df['hour']):
    #     if hour >= 12:
    #         df.loc[index, 'AM OR PM'] = 'PM'
    #     else:
    #         df.loc[index, 'AM OR PM'] = 'AM'

    # better approach
    df['period'] = df['date'].dt.strftime('%p')

    df['user'] = df['user'].astype(str).str.strip()
    df['message'] = df['message'].astype(str).str.strip()
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Feature Engineering for EDA, NLP and ML
    df['month_num'] = df['date'].dt.month
    df['day_name'] = df['date'].dt.day_name()
    df['msg_length'] = df['message'].str.len().fillna(0).astype(int)
    df['word_count'] = df['message'].str.split().str.len().fillna(0).astype(int)
    df['has_media'] = df['message'].str.contains('omitted', case=False, na=False).astype(int)
    df['has_link'] = df['message'].apply(lambda x: 1 if re.search(r'https?://\S+', str(x)) else 0).astype(int)

    try:
        df['has_emoji'] = df['message'].apply(lambda x: 1 if any(c in emoji.EMOJI_DATA for c in str(x)) else 0).astype(int)
    except Exception:
        emoji_pattern = re.compile(r'[\U00010000-\U0010ffff]', flags=re.UNICODE)
        df['has_emoji'] = df['message'].apply(lambda x: 1 if emoji_pattern.search(str(x)) else 0).astype(int)

    df['is_weekend'] = df['day_name'].isin(['Saturday', 'Sunday']).astype(int)

    return df


# Module-level execution for backward compatibility and direct import
try:
    with open('chat.txt', 'r', encoding='utf-8') as _f:
        _raw_data = _f.read()
    df = preprocess(_raw_data)
except Exception:
    df = pd.DataFrame()

if __name__ == '__main__':
    print("Preprocessing WhatsApp Chat...")
    print(f"Total processed records: {len(df)}")
    print("\nColumns:", df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())
    try:
        df.to_csv('cleaned_chat.csv', index=False)
        print("\nSaved cleaned data to 'cleaned_chat.csv'.")
    except Exception:
        print("\nDataFrame ready in memory.")
