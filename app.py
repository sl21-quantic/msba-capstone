import streamlit as st
import pandas as pd
import psycopg, os
import altair as alt

import folium
from streamlit_folium import st_folium, folium_static

import os
import openai

from sqlalchemy import (
    create_engine,
    MetaData,
    Table,
    Column,
    String,
    Integer,
    select,
    text
)

from sqlalchemy.orm import sessionmaker
from IPython.display import Markdown, display

from llama_index.core import SQLDatabase
from llama_index.llms.openai import OpenAI

from llama_index.core.indices.struct_store.sql_query import (
    SQLTableRetrieverQueryEngine,
)

from llama_index.core.objects import (
    SQLTableNodeMapping,
    ObjectIndex,
    SQLTableSchema,
)
from llama_index.core import VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding

#OPENAI_API_KEY read as an environment variable

llm = OpenAI(temperature=0.1, model="gpt-4.1-mini")

def highlight_alternate_rows(row):
    if row.name % 2 == 0:  # Even-indexed rows
        return ['background-color: #f2f2f2'] * len(row)  # Light grey
    else:  # Odd-indexed rows
        return ['background-color: #ffffff'] * len(row)  # White

# Define the formatting function
def format_number_with_commas(option):
    # Format the number as a string with commas
    return f"${option:,.0f}"


def dfdark(styler):
    #styler.background_gradient(cmap='coolwarm')
    #styler.color('white')
    styler.set_table_styles([
        {
            "selector":"thead",
            "props":[("background-color","grey")]
        },
        {
            "selector":"tbody tr:nth-child(even)",
            "props":[("background-color","lightgrey")]
        },
        {
            "selector":"th.row_heading",
            "props":[("background-color","grey")]
        },
        {
            "selector":"td",
            "props":[("border","white")]
        },

    ])
    return styler
    #styler.format(color='grey')


# 1. Define the connection string
# Format: postgresql://user:password@host:port/database_name
DATABASE_URL = "postgresql://postgres:quantic@localhost:5432/Capstone"

# 2. Create the engine
# The engine acts as a central source of connection management
engine = create_engine(DATABASE_URL)

#3. Create session to interact with the database_name# 6. Create a session to interact with the database
Session = sessionmaker(bind=engine)
session = Session()

#4. Set the search_path to the efficiency schema so we don't need to prefix
query_set = 'set search_path to efficiency'
session.execute(text(query_set))
session.commit() # Commit the change

sql_database = SQLDatabase(engine)

table_node_mapping = SQLTableNodeMapping(sql_database)

table_schema_objs = [
    (SQLTableSchema(table_name="meetings")),
    (SQLTableSchema(table_name="jira_epics")),
    (SQLTableSchema(table_name="jira_stories")),
    (SQLTableSchema(table_name="training"))
]  # add a SQLTableSchema for each table

obj_index = ObjectIndex.from_objects(
    table_schema_objs,
    table_node_mapping,
    VectorStoreIndex,
    embed_model=OpenAIEmbedding(model="text-embedding-3-small"),
)
query_engine = SQLTableRetrieverQueryEngine(
    sql_database, obj_index.as_retriever(similarity_top_k=1)
)

st.title (":blue[Developer Efficiency]")


## Number of JIRA Stories resolved by Month
##
project_list = ['ATLAS','CIDW']

selected_project = st.selectbox("Select project to filter by",
                                project_list)

st.header("JIRA Epics", divider=True)
st.subheader ("Wait time > :blue[2 weeks] & Num Stories over two weeks > :blue[1]")

num_jira_epics = f"""
    select key, num_days, num_stories, total_wait_time, stories_greater_14
    from jira_epics where
    stories_greater_14 > 1 and
    total_wait_time > 14 and
    project = '{selected_project}'
"""
df_num_epics = pd.read_sql_query(num_jira_epics, con=engine)
df_num_epics ['Flow Efficiency'] = (df_num_epics ['num_days'] -
                df_num_epics ['total_wait_time']) / df_num_epics ['num_days']

styled_df_num_epics = df_num_epics.style.apply(highlight_alternate_rows, axis=1)

format_dict = {
    'num_days':'{:,.0f}',
    'num_stories':'{:,.0f}',
    'total_wait_time':'{:,.0f}',
    'stories_greater_14':'{:,.0f}',
    'Flow Efficiency':'{:.0%}'
}
styled_df_num_epics = styled_df_num_epics.format(format_dict)

st.dataframe(styled_df_num_epics,
            column_config={
                "key": st.column_config.Column("Key"),
                "num_days": st.column_config.NumberColumn("# Days"),
                "num_stories": st.column_config.NumberColumn("# Stories"),
                "total_wait_time": st.column_config.NumberColumn("Total Wait Time"),
                "stories_greater_14": st.column_config.NumberColumn("Stories > 14"),
                "Flow Efficiency": st.column_config.NumberColumn("Flow Efficiency")
            },
            hide_index=True)

st.header("JIRA Stories Resolved By Month", divider=True)

num_jira_month_query = f"select date_part ('month', resolved) as mon_resolved, \
                count(*) as cnt from jira_stories \
                where project = '{selected_project}' \
                group by mon_resolved order by mon_resolved"

df = pd.read_sql_query(num_jira_month_query,con=engine)

## End of JIRA Stories resolved by month


bar_chart = alt.Chart(df).mark_bar().encode(
    x=alt.X('mon_resolved', axis=alt.Axis(title='Month')).sort('-y'),
    y=alt.Y('cnt', axis=alt.Axis(title='Count')),
    color=alt.Color('cnt:Q', legend=None, scale=alt.Scale(range=['green', 'red'])),
    tooltip = ['mon_resolved','cnt']
)
st.altair_chart(bar_chart, use_container_width=True)


st.header ("Story Points vs. Days Complete", divider=True)

query_box = f"""
select story_points, num_days from jira_stories
where project = '{selected_project}' and story_points is not null
"""

boxdata = pd.read_sql_query(query_box,con=engine)

# Create box plot with customized properties
boxplot = alt.Chart(boxdata).mark_boxplot(
    size=80,          # Set the size of the boxes to 20
    opacity=0.7       # Set the opacity of the boxes to 0.7
).encode(
    x=alt.X('story_points:O', axis=alt.Axis(title='Story Points')),
    y=alt.Y('num_days', title='Days to Complete'),
    color=alt.Color('story_points:O', legend=None, scale=alt.Scale(range=['green', 'red'])),
    tooltip=alt.Tooltip("mean(num_days)"),
)
st.altair_chart(boxplot, use_container_width=True)
#
#x='story_points:O',
#y='num_days:Q',
#color='story_points:O'



st.header ("Total Points, Total Stories, Total Trainings", divider=True)
st.subheader (":blue[Top 10]")

query_1 = f"""
select j.hash_user as hash_user, j.sum_points as sum_points,
j.total_stories as total_stories, t.sum_trainings as sum_trainings
from

(select j.hash_user as hash_user, sum (j.story_points) as sum_points,
 count(*) as total_stories
 from jira_stories j
 where j.project='{selected_project}'
 and j.story_points is not null
 group by j.hash_user
 order by sum_points desc
) j,

(
 select t.hash_user, count(*) as sum_trainings from
 training t
 group by hash_user
) t

where j.hash_user = t.hash_user
order by sum_points desc
limit 10
"""

df_query_1 = pd.read_sql_query(query_1, con=engine)
df_query_1['User'] = 'User_' + df_query_1.index.astype(str)
df_query_1.drop('hash_user', axis=1, inplace=True)

styled_df_query_1 = df_query_1.style.apply(highlight_alternate_rows, axis=1)

format_dict = {
    'sum_points':'{:,.0f}',
    'total_stories':'{:,.0f}',
    'sum_trainings':'{:,.0f}',
}
styled_df_query_1 = styled_df_query_1.format(format_dict)

st.dataframe(styled_df_query_1,
            column_order=(  "User", "sum_points",
                            "total_stories", "sum_trainings"),
            column_config={
                "User": st.column_config.Column("User"
                ,width="medium"
                ),
                "sum_points": st.column_config.NumberColumn(
                "Num Points", width="small"  # or "small", "medium", or an integer like 300
                ),
                "total_stories": st.column_config.Column("Num Stories"
                ,width="small"  # or "small", "medium", or an integer like 300
                ),
                "sum_trainings": st.column_config.Column("Num Trainings"
                ,width="small"  # or "small", "medium", or an integer like 300
                )
            },
hide_index=True)

st.header ("Meeting Data", divider=True)
query_2 = """
    select hash_user,
    avg(num_meetings) as "Avg # of Meetings",
    avg(total_time_min) as "Avg time (mins)",
    avg(total_recurring) as "Avg # of Recurring"
    from meetings group by hash_user
"""
salary_list = [200000,400000,500000,700000,1000000]
selected_salary = st.selectbox("Select salary to use",
        salary_list, format_func=format_number_with_commas)

df_query_2 = pd.read_sql_query(query_2, con=engine)
cost_per_min = selected_salary / 52 / 40 / 60

df_query_2['User'] = 'User_' + df_query_2.index.astype(str)
df_query_2.drop('hash_user', axis=1, inplace=True)

df_query_2['Total Cost'] = df_query_2['Avg time (mins)'] * cost_per_min
df_query_2['% of week'] = df_query_2['Avg time (mins)'] / (40 * 60)

styled_df_query_2 = df_query_2.style.apply(highlight_alternate_rows, axis=1)

format_dict_2 = {
    'Avg # of Meetings':'{:,.0f}',
    'Avg time (mins)':'{:,.0f}',
    'Avg # of Recurring':'{:,.0f}',
    'Total Cost': '${:,.0f}',
    '% of week':'{:.0%}'
}
styled_df_query_2 = styled_df_query_2.format(format_dict_2)
st.dataframe(styled_df_query_2,
        column_order=(  "User", "Avg # of Meetings",
                        "Avg time (mins)", "Avg # of Recurring",
                        "Total Cost","% of week"),
        column_config={
            "User": st.column_config.Column("User"
            ,width="small"
            ),
            "Avg # of Meetings": st.column_config.NumberColumn(
            "Avg # of Meetings", width="small"  # or "small", "medium", or an integer like 300
            ),
            "Avg time (mins)": st.column_config.Column("Avg time (mins)"
            ,width="small"  # or "small", "medium", or an integer like 300
            ),
            "Avg # of Recurring": st.column_config.Column("Avg # of Recurring"
            ,width="small"  # or "small", "medium", or an integer like 300
            ),
            "Total Cost": st.column_config.Column("Total Cost"
            ,width="small"  # or "small", "medium", or an integer like 300
            ),
            "% of week": st.column_config.Column("% of week"
            ,width="small"  # or "small", "medium", or an integer like 300
            )
        },
hide_index=True)

st.header ("Interact AI", divider=True)

user_query = st.text_input("Enter your query:")

if user_query:
    response = query_engine.query(user_query)
    st.write(str(response))
