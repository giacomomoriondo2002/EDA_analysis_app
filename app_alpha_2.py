from dash import Dash, dcc, html,Input, Output,State, callback,no_update,ctx
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import pandas as pd
import EDA_analysis_module as EDA
import bioread
import os

#futuri update: 1) introdurre con scipy.resample_poly la possibilità di fare resampling della traccia
#               2) sistemare il modo in cui è gestito il processing delle tracce: rendere il tutto più efficiente.
#                  dividere il processing della traccia e dei driver, compresi i dataset associati.






header='Hi user, welcome to EDA Analysis app'
text='EDA Analysis app version: alpha 2. This app is concived to make EDA analysis easy and intuitive'
#settings che l'utente modificherà durante le operazioni o con degli input. Questi sono i valori di default
User_settings={'filetype': 'acq','channel': None,'skiprows': None,
            'trace_column': 'second','tvec':'raw','fs':'auto','markers_mode':'auto',
                'custom_markers':None, 'filter':False, 't0':None, 'tf':None, 'order':8, 'cutoff_freq':'optimize',
                'bounds':(1,20), 'grid_spacing':1, 'weight':100, 'skin_param':'auto', 'delimiter':' ',
                'vis_choice':['driver','tonic driver','phasic driver'],
                'save_choice':['time','trace'],
                'file_to_save_name':'file_name.txt',
                'log_note':None,
                'work_folder':None,
                'analysis_param':{'param':None,
                                  'delta':0.2,
                                  'toll':0,
                                  'Interpolation_grid_spacing':5,
                                  'driver_cutoff_frequency':None,
                                  'driver_filter_order':8,
                                  'correct_for_mins_duplication':False,
                                  'include_mins':False,
                                  'd':'auto',
                                  'atol_patcher':1e-10,
                                  'epsilon':None,
                                  'filter_driver':False
                                  }
                }   


present_traces={'time':None,'trace':None,'filtered trace':None,'driver':None,'filtered driver':None,'relevant peaks':None,'tonic driver':None,
                'phasic driver':None,'Interpolation grid':None, 'phasic relevant mask':None,'Interpeak mask':None, 'phasic relevant mask':None,
                'markers':None}

app=Dash(__name__, suppress_callback_exceptions=True,external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css"
    ])

app.layout=html.Div(children=[html.Div(children=[ html.Div(children=[html.Button( id='save_choices',
                                        n_clicks=0,
                                        children=[
                                            html.I(className="bi bi-save icon-large"),
                                            html.Div("Save options")
                                        ],
                                        className='app-button save-button')],className='save-button-div'),   
                dcc.Store(id='user_settings',data=User_settings),
                dcc.Store(id='present_traces',data=present_traces),
                html.H1(children=header),
                html.Div(children=text),
                
                html.H3('Select a trace'),
                html.Div([
                    dcc.Input(placeholder='select a folder', type='text', id='folder_path',className='input-large'),
                    html.Button(id='submit-button-state', n_clicks=0, children='surf'),
                ],className='folder-bar'),
                
                html.Div(id='sel_folder_path'), 
                
                html.Div([
                    dcc.Dropdown(id='files_in_folder', placeholder='select file',className='dropdown-large'), 
                    html.Div(id='selected_file_name'),
                    
                    html.Div([
                        html.Label('skiprows'),
                        dcc.Input(id='skip_rows', type='number', value=0, min=0, step=1,className='input-small'),
                        html.Label('trace column'),
                        dcc.RadioItems(id='trace_column', value='second', options=[{'label':'first','value':'first'},
                                                                                   {'label':'second','value':'second'}]),
                    ], id='text_input_container', style={'display': 'none'}),

                    html.Div([
                        dcc.RadioItems(id='channel_selection', options=[], value=None)
                    ], id='channel_input_container', style={'display': 'none'}),
                    
                    html.Button(id='open-button-state', n_clicks=0, children='open'),html.Button(id='reset_data',n_clicks=0,children='reset')                      
                ]),
                 html.Div(id='analysis_division',style={'display':'none'},children=[   
                 html.Div([html.Button(id='time-setting-button',n_clicks=0,children='time axis settings'),
                           dcc.Dropdown(id='time-settings-dropdown',options=[{'label':'time option','value':'time_option'},
                                                                    {'label':'sample frequency','value':'sample_frequency'}],
                                                                    style={'display': 'none'},className='dropdown-medium',placeholder='select option to change'),                                
                           html.Div(dcc.RadioItems(id='time_option_choice',
                                                   options=[],
                                                   value=None,
                                                style={'display':'none'}),
                                                ),
                                                html.Div(id='input_create_vector',children=[dcc.Input(placeholder='t0',id='t0_create_vector',value=None,type='number',className='input-small'),
                                                          dcc.Input(className='input-small',placeholder='tf',id='tf_create_vector',value=None,type='number')],style={'display':'none'}),
                                                html.Div(id='input_sample_frequency',children=[dcc.Input(placeholder='fs',id='sampled_frequency',value=None,type='number',className='input-small')],style={'display':'none'})
                                                
                ]),
                #filtro traccia
                html.Div(id='filter_trace_block',children=[html.Button(id='filter_trace_button',n_clicks=0,children='filter trace'),
                                                           html.Button(id='filter_trace_button_options',n_clicks=0,children='filter trace options')],style={'display':'none'}),
                html.Div(style={'display':'none'},id='filter_trace_options',children=[dcc.Dropdown(placeholder='select option to change',id='filter_options',value=None,options=[{'label':'cutoff frequency','value':'cutoff_frequency'},
                                                                                                                  {'label':'filter order','value':'filter_order'}],className='dropdown-medium')
                                                             ]),
                html.Div(style={'display':'none'},id='filter_trace_secondary_options',children=[dcc.RadioItems(id='filter_secondary_options',value=None,options=[])
                                                             ]),
                html.Div(children=[dcc.Input(id='filter_third_options',value=None,placeholder='insert cutoff frequency',type='number',className='input-small')],style={'display':'none'},id='filter_trace_third_options'),
                #pulsante per usare il filtro del driver nel calcolo del phasic driver
                html.Div(id='filter_driver_block_div',children=[html.Button(id='filter_driver_button',n_clicks=0,children='Use filtered driver')],style={'display':'none'}),
                                                           

                html.Div(id='advanced_analysis_settings_button_div',children=[html.Button(id='advanced_analysis_settings_button',children='advanced analysis options',n_clicks=0)]), 
                html.Div(id='advanced_analysis_settings_div',children=[dcc.Dropdown(placeholder='select option to change',id='advanced_analysis_settings_1_dw',options=[{'label':'patch settings','value':'patch'},
                                                                                                                                {'label':'driver analysis settings','value':'driver_analysis'},
                                                                                                                                 {'label':'deconvolution settings','value':'deconvolution'}],style={'display':'none'},className='dropdown-medium'),
                                                                       dcc.Dropdown(placeholder='select option to change',id='advanced_analysis_settings_2_dw',options=[],style={'display':'none'},className='dropdown-medium')]), 

                html.Div(id='andvanced_settings_input_manager_div',children=[html.Div(children=[dcc.Input(id='input_choices_advanced_analysis_settings',value=None,type='number',className='input-small')],id='input_choices_advanced_analysis_settings_div',style={'display':'none'}),
                                                                                                dcc.RadioItems(id='Radio_choices_advanced_analysis_settings',value=None,options=[]),
                                                                                                html.Button(id='button_choices_advanced_analysis_settings_im',n_clicks=0,style={'display':'none'}),
                                                                                                html.Button(id='button_choices_advanced_analysis_settings_cmd',n_clicks=0,style={'display':'none'}),
                                                                                                html.Div(children=[dcc.Input(id='input_choices_advanced_analysis_settings_d',value=None,type='number')],id='input_choices_advanced_analysis_settings_div_d',style={'display':'none'})
                                                                                                ],style={'display':'none'}
                                                                                      ),                                                                                                
                html.Div(children=[html.Button(id='analyse_data_button',children='analyse trace',n_clicks=0)],id='anal_button_div',style={'display':'none'}),
                html.Div(id='tl_ts_param_div',children=[html.Label('tau long'),
                                                        dcc.Input(id='tl_param_input',type='number',placeholder='tau long',value=None,className='input-small'),
                                                        html.Label('tau short'),
                                                        dcc.Input(id='ts_param_input',type='number',placeholder='tau short',value=None,className='input-small')],),   



                html.Div(id='vis_choice_button_div',children=[html.Button(id='vis_choice_button',n_clicks=0,children='change visualisation choice')]),   #questo per decidere che plot fare   
                dcc.Checklist(id='visualisation_choice_checklist',options=[{'label':'driver','value':'driver'},
                {'label':'tonic driver','value':'tonic driver'},
                {'label':'phasic driver','value':'phasic driver'},
                {'label':'patched trace','value':'patched trace'},
                {'label':'relevant peaks','value':'relevant peaks'},
                {'label':'relevant mask','value':'relevant mask'},
                {'label':'interpeak mask','value':'interpeak mask'},
                {'label':'interpolation grid','value':'interpolation grid'},
                {'label':'phasic relevant mask','value':'phasic relevant mask'},
                {'label':'phasic relevant peaks','value':'phasic relevant peaks'}],style={'display':'none'},value=User_settings['vis_choice']), #compare solo quando le scelte sono state fatte 
                html.Button(id='open_save_on_txt_choice_list_button',n_clicks=0,children='save files'),
                dcc.Input(id='file_name_input',type='text',style={'display':'none'},placeholder='file name',className='input-medium'),
                dcc.Checklist(id='save_on_txt_file_checklist',options=[{'label':'time','value':'time'}],style={'display':'none'},value=['time']),
                html.Div(id='save_on_txt_file_div',children=[html.Button(id='save_on_txt_file_button',n_clicks=0,children='confirm and save')],style={'display':'none'}),
                dcc.Textarea(id='log_file_text',style={'display':'none'},value='insert log notes')
                
                ])
                
                ]),


                html.Div(dcc.Loading(dcc.Graph(id='trace_plot'),className='custom-loading', style={
        "position": "relative"},overlay_style={"visibility": "visible", "filter": "blur(1px)"},type='circle')),

                html.Div(dcc.Loading(dcc.Graph(id='driver_plot'),className='custom-loading', style={
        "position": "relative"},overlay_style={"visibility": "visible", "filter": "blur(1px)"},type='circle')),

                html.H3(id='saving_confirm_message'),
                dcc.Interval(
                                id='delayed-trigger',
                                interval=10000,   # 10000 ms = 10 secondi
                                n_intervals=0,
                                disabled=True
                            )



                

                 
])


@callback(
    Output('sel_folder_path', component_property='children'),
    Output('files_in_folder', component_property='options'),
    Input('submit-button-state', component_property='n_clicks'),
    State('folder_path', component_property='value'),
)   
def folder_path_handler(n_clicks, fpath):
    if fpath is None:
        return '', []
    else:
        if not os.path.isdir(fpath):
            return 'Folder not found', []
        else:
            Files=os.listdir(fpath)
            Intersting_files=[]
            for x in Files:
                if x.endswith('.acq') or x.endswith('.txt') or x.endswith('.csv'):
                    Intersting_files.append(x)
            return f'selected folder is {fpath}', [{'label':f, 'value':f} for f in Intersting_files]


@callback(
     Output('selected_file_name', component_property='children'),
     Output('channel_selection', component_property='options'),
     Output('text_input_container', component_property='style'),
     Output('channel_input_container', component_property='style'),
     Input('files_in_folder', component_property='value'),
     State('folder_path', 'value'),
     prevent_initial_call=True
)
def file_type(fname, fpath):
    if not fname or not fpath:
        return 'Missing file selection', [], {'display': 'none'}, {'display': 'none'}
    
    ftype = fname.split('.')[-1].lower()
    fstring = os.path.join(fpath, fname)

    if ftype == 'acq':
        Data = bioread.read(fstring)
        Nchannels = len(Data.channels)
        piece = [{'label':f'Channel {i+1}', 'value':i+1} for i in range(Nchannels)]
        return f'selected file {fname}', piece, {'display': 'none'}, {'display': 'block'}
    else:
        return f'selected file {fname}', [], {'display': 'block'}, {'display': 'none'}


#Apertura analysis division:

@callback(Output('analysis_division','style'),
        Input('open-button-state','n_clicks'),
          Input('reset_data','n_clicks'),
          prevent_initial_call=True 
)
def anal_div_show(cl1,cl2):
    trigger=ctx.triggered_id
    if trigger=='open-button-state':
         return {'display':'block'}
    elif trigger=='reset_data':
         return {'display':'none'}
    else:
        return {'display':'none'}




#Qui gestione dell'asse temporale
@callback(
        Output('time-settings-dropdown','style'),    #pulsante per aprire i settings
        Input('time-setting-button','n_clicks'),
)
def time_settings_dropdw(n_clicks):     
        if n_clicks % 2==0: #click pari: chiude il dropdown
            return {'display':'none'}
        else:
            return {'display':'block'}
@callback(                                            #scelte primarie
    Output('time_option_choice', 'options'),
    Output('time_option_choice', 'style'),
    Output('time_option_choice', 'value'),
    Input('time-settings-dropdown', 'value'),
    Input('time-setting-button', 'n_clicks'),
    State('user_settings','data'),
    prevent_initial_call=True
)
def time_settings_input(selection, nclicks,user_param):
    if nclicks is None or nclicks % 2 == 0:
        styledrd = {'display': 'none'}
    else:
        styledrd = {'display': 'block'}

    if selection == 'time_option':
        if user_param['filetype']=='acq':
            return [
                {'label': 'fix', 'value': 'fix'},
                {'label': 'raw', 'value': 'raw'},
                #{'label': 'create', 'value': 'create'},   Non vale per gli acq
                # {'label': 'custom array', 'value': 'custom_array'}  #questo per il momento non lo metto
            ], styledrd,user_param['tvec']
        else:
            return [
                {'label': 'fix', 'value': 'fix'},
                {'label': 'raw', 'value': 'raw'},
                {'label': 'create', 'value': 'create'}] ,styledrd,user_param['tvec']  #vale per i txt/csv
                # {'label': 'custom array', 'value': 'custom_array'}  #questo per il momento non lo metto

    if selection == 'sample_frequency':
        if user_param['fs']=='auto':
            value='auto'
        else: 
            value='custom'
        return [
            {'label': 'auto', 'value': 'auto'},
            {'label': 'custom', 'value': 'custom'}
        ], styledrd,value

    return [], {'display': 'none'},None


@callback(
        Output('input_create_vector','style'),
        Output('input_sample_frequency','style'),
        Input('time_option_choice','value'),
        Input('time-setting-button','n_clicks'),
        prevent_initial_call=True                 #possibili scelte secondarie 
        )
def time_settings_secondary_input(selection,nclicks):  
        if selection=='create':
            if nclicks is None or (nclicks % 2==0):
                styledrd={'display':'none'},{'display':'none'}
            else: 
                styledrd={'display':'block'},{'display':'none'}
            return styledrd
        if selection=='custom':
            if nclicks is None or (nclicks % 2==0):
                styledrd={'display':'none'},{'display':'none'}
            else: 
                styledrd={'display':'none'},{'display':'block'}
            return styledrd
        return {'display':'none'},{'display':'none'}




#FILTRO DEL SEGNALE


#pulsante aprtura open--> apri filtro segnale
@callback(
        Output('filter_trace_block','style'),
        Input('open-button-state', 'n_clicks'),
        prevent_initial_call=True
)       
def open_filter_block_button(n_clicks):
    return {'display':'block'}

#pulsante aprtura impostazioni del filtro: scelte primarie: order o cutoff freq
@callback(
        Output('filter_trace_options','style'),
        Input('filter_trace_button_options', 'n_clicks'),
        prevent_initial_call=True
)
def open_filter_options(nc1):           
    if nc1 is None or nc1 % 2==0:
        return {'display':'none'}
    else: 
        return {'display':'block'}

# scelta impostazioni secondarie: 
@callback(
        Output('filter_trace_secondary_options','style'),
        Output('filter_secondary_options','value'),
        Output('filter_secondary_options','options'),
        Input('filter_trace_button_options', 'n_clicks'),
        Input('filter_options', 'value'),
        State('user_settings', 'data'),
        prevent_initial_call=True
)
def open_filter_choice(nclick,choice,User_settings):
    if choice=='cutoff_frequency':
        if nclick is None or nclick % 2==0:
            return {'display':'none'},User_settings['cutoff_freq'],[]
        else: 
            if isinstance(User_settings['cutoff_freq'],str) and User_settings['cutoff_freq']=='optimize':
                val='optimize'
            else: 
                val='custom'
            return {'display':'block'},val,[{'label':'optimize cutoff frequency','value':'optimize'},
                                                                     {'label':'custom','value':'custom'}]
    elif choice=='filter_order':
        if nclick is None or nclick % 2==0:
            return {'display':'none'},User_settings['order'],[]
        else: 
            return {'display':'block'},User_settings['order'],[{'label':'4','value':4},
                                                                     {'label':'8','value':8},
                                                                     {'label':'16','value':16},
                                                                     {'label':'32','value':32}]
        
    return {},None,[]


#Scelte possibile impostazione terziaria
@callback(
        Output('filter_trace_third_options','style'),
        Output('filter_third_options','value'),
        Input('filter_trace_button_options', 'n_clicks'),
        Input('filter_secondary_options','value'),
        State('user_settings','data'),
        prevent_initial_call=True
)

def open_filter_third_choice(nclick,choice,User_settings):
    if choice=='custom':
        if nclick is None or nclick % 2==0:
            return {'display':'none'},None
        else: 
            if isinstance(User_settings['cutoff_freq'],(float,int)):
                val=User_settings['cutoff_freq']
            elif User_settings['cutoff_freq']=='optimize':
                val=None  # metto un valore di default
            return {'display':'block'},val
    return {'display':'none'},None








#GESTIONE PARAMETRI DI ANALISI
@callback(    #Apertuna dei settings avanzati
        Output('advanced_analysis_settings_div','style'),
        Output('advanced_analysis_settings_1_dw','style'),
        Input('advanced_analysis_settings_button','n_clicks'),
)
def open_advanced_settings_1_dropdown(nclick):
    if nclick is None or nclick % 2 ==0:
        return {'display':'none'},{'display':'none'}
    else:
        return {'display':'block'},{'display':'block'}


#Gestione della scelta dell'argomento: patch, driver o anticonvoluzione

@callback(Output('advanced_analysis_settings_2_dw','style'),
          Output('advanced_analysis_settings_2_dw','options'),
          Input('advanced_analysis_settings_1_dw','value'),
          Input('advanced_analysis_settings_button','n_clicks'),
          prevent_initial_call=True
)
def open_advanced_settings_2_dropdown(scelta_1,n_click):
    if scelta_1=='patch':
        options=[{'label':'d','value':'d'},{'label':'atol patcher','value':'atol_patcher'}]
        if n_click is None or n_click % 2 ==0:
            return {'display':'none'},[]
        else: 
           return {'display':'block'},options

    elif scelta_1=='driver_analysis':
        options=[{'label':'driver filter order','value':'driver_filter_order'},
                 {'label':'driver cutoff frequency','value':'driver_cutoff_frequency'},
                 {'label':'delta','value':'delta'},
                 {'label':'tollerance','value':'toll'},
                 {'label':'include minima','value':'include_mins'},
                 {'label':'Interpolation grid spacing','value':'Interpolation_grid_spacing'},
                 {'label':'correct for minima duplication','value':'correct_for_mins_duplication'},
                 ]
        if n_click is None or n_click % 2 ==0:
            return {'display':'none'},[]
        else: 
           return {'display':'block'},options
        
    if scelta_1=='deconvolution':
        options=[{'label':'deconvolution function','value':'function'},{'label':'regularisation parameter','value':'epsilon'}]
        if n_click is None or n_click % 2 ==0:
            return {'display':'none'},[]
        else: 
           return {'display':'block'},options
    return {'display':'none'},[]

#Gestione degli input delle scelte avanzate
@callback(Output('andvanced_settings_input_manager_div','style'),
          Output('input_choices_advanced_analysis_settings_div','style'),
          Output('input_choices_advanced_analysis_settings','value'),
          Output('input_choices_advanced_analysis_settings','placeholder'),
          Output('input_choices_advanced_analysis_settings','min'),
          Output('input_choices_advanced_analysis_settings','max'),
          Output('input_choices_advanced_analysis_settings','step'),

          Output('Radio_choices_advanced_analysis_settings','style'),
          Output('Radio_choices_advanced_analysis_settings','options'),
          Output('Radio_choices_advanced_analysis_settings','value'),
          
          Output('button_choices_advanced_analysis_settings_im','style'),
          Output('button_choices_advanced_analysis_settings_im','children'),

          Output('button_choices_advanced_analysis_settings_cmd','style'),
          Output('button_choices_advanced_analysis_settings_cmd','children'),


          Input('advanced_analysis_settings_2_dw','value'),
          State('advanced_analysis_settings_1_dw','value'),   #questo lo metto per comodità
          Input('advanced_analysis_settings_button','n_clicks'),
          Input('button_choices_advanced_analysis_settings_im','n_clicks'),
          Input('button_choices_advanced_analysis_settings_cmd','n_clicks'),
          State('user_settings','data'),
          prevent_initial_call=True
)
def open_advanced_settings_input_manager(scelte_campi_2,scelte_campi_1,n_click,n_click_button_2,n_click_button_3,user_settings):
    anal_param=user_settings['analysis_param']
    if scelte_campi_1=='driver_analysis':
        #quelli a cui serve un input sono: driver_cutoff_frequency,delta,Interpolation_grid_spacing,toll
        if scelte_campi_2=='driver_cutoff_frequency':
            if n_click is None or n_click % 2 ==0:
                return {'display':'none'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''
            else:
                return {'display':'block'},{'display':'block'},anal_param['driver_cutoff_frequency'],'driver cutoff frequency',0,None,0.001,      {'display':'none'},[],None,     {'display':'none'},'',    {'display':'none'},''
        elif scelte_campi_2=='delta':
            if n_click is None or n_click % 2 ==0:
                return {'display':'none'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},'',   {'display':'none'},''
            else:
                return {'display':'block'},{'display':'block'},anal_param['delta'],'delta',0,None,0.001,      {'display':'none'},[],None,     {'display':'none'},'',  {'display':'none'},''
        elif scelte_campi_2=='Interpolation_grid_spacing':
            if n_click is None or n_click % 2 ==0:
                return {'display':'none'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},''      ,{'display':'none'},''
            else:
                return {'display':'block'},{'display':'block'},anal_param['Interpolation_grid_spacing'],'Interpolation grid spacing',0,None,0.001,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''
        elif scelte_campi_2=='toll':
            if n_click is None or n_click % 2 ==0:
                return {'display':'none'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},'',   {'display':'none'},''
            else:
                return {'display':'block'},{'display':'block'},anal_param['toll'],'tollerance',0,None,1,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''
        #quelli a cui serve un bottone sono: correct for mins duplication, include minima
        elif scelte_campi_2=='correct_for_mins_duplication':
            if n_click is None or n_click % 2 ==0:
                return {'display':'block'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''
            else:
                if (not anal_param['correct_for_mins_duplication']) and (n_click_button_3 is None or n_click_button_3 % 2 ==0):
                    style={'display':'block','backgroundColor': 'lightcoral'}
                elif (not anal_param['correct_for_mins_duplication'] and (n_click_button_3 % 2 !=0)) or (anal_param['correct_for_mins_duplication'] and (n_click_button_3 is None or n_click_button_3 % 2 ==0)):   #modifichi il bottone
                    style={'display':'block','backgroundColor': 'lightyellow'}
                elif anal_param['correct_for_mins_duplication']:
                    style={'display':'block','backgroundColor': 'lightgreen'}
                return {'display':'block'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,   {'display':'none'},'',  style,'correct for mins duplication',
        elif scelte_campi_2=='include_mins':
            if n_click is None or n_click % 2 ==0:
                return {'display':'block'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''
            else:
                if (not anal_param['include_mins']) and (n_click_button_2 is None or n_click_button_2 % 2 ==0):
                    style={'display':'block','backgroundColor': 'lightcoral'}
                elif (not anal_param['include_mins'] and (n_click_button_2 % 2 !=0)) or (anal_param['include_mins'] and (n_click_button_2 is None or n_click_button_2 % 2 ==0)):   #modifichi il bottone
                    style={'display':'block','backgroundColor': 'lightyellow'}
                elif anal_param['include_mins']:
                    style={'display':'block','backgroundColor': 'lightgreen'}
                return {'display':'block'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,   style,'include minima',  {'display':'none'},''


        #quelli per cui serve un radioitems sono: driver filter order
        elif scelte_campi_2=='driver_filter_order':
            if n_click is None or n_click % 2 ==0:
                return {'display':'none'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''
            else:
                options=[{'label':'4','value':4},
                         {'label':'8','value':8},
                         {'label':'16','value':16},
                         {'label':'32','value':32}]
                return {'display':'block'},{'display':'none'},None,'',None,None,None,      {'display':'block'},options,anal_param['driver_filter_order'],     {'display':'none'},''  ,{'display':'none'},''


    #serve sia il radio che un altro input
    if scelte_campi_1=='patch':
        if scelte_campi_2=='d':
             if n_click is None or n_click % 2 ==0:
                return {'display':'none'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''
             else:
                options=[{'label':'auto','value':'auto'},{'label':'custom','value':'custom'}]
                if isinstance(anal_param['d'],str) and anal_param['d']=='auto':
                    value='auto'
                else:
                    value='custom'
                return {'display':'block'},{'display':'none'},None,'',None,None,None,      {'display':'block'},options,value,     {'display':'none'},''  ,{'display':'none'},''
        if scelte_campi_2=='atol_patcher':
             if n_click is None or n_click % 2 ==0:
                return {'display':'none'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''
             else:
                return {'display':'block'},{'display':'block'},anal_param['atol_patcher'],'atol patcher',0,None,1e-10,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''
    

    if scelte_campi_1=='deconvolution':
       if scelte_campi_2=='epsilon':
             if n_click is None or n_click % 2 ==0:
                return {'display':'none'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''
             else:
                options=[{'label':'auto','value':'auto'},{'label':'custom','value':'custom'}]
                if anal_param['epsilon'] is None:
                    value='auto'
                else:
                    value='custom'
                return {'display':'block'},{'display':'none'},None,'',None,None,None,      {'display':'block'},options,value,     {'display':'none'},''  ,{'display':'none'},''



    return {'display':'none'},{'display':'none'},None,'',None,None,None,      {'display':'none'},[],None,     {'display':'none'},''  ,{'display':'none'},''

#input per cambiare d e eplsilon se l'utente vuole inserirlo manualmente
@callback(
    Output('input_choices_advanced_analysis_settings_div_d','style'),
    Output('input_choices_advanced_analysis_settings_d','value'),
    Output('input_choices_advanced_analysis_settings_d','placeholder'),
    Output('input_choices_advanced_analysis_settings_d','min'),
    Output('input_choices_advanced_analysis_settings_d','step'),
    Input('Radio_choices_advanced_analysis_settings','value'),
    State('advanced_analysis_settings_1_dw','value'),
    State('advanced_analysis_settings_2_dw','value'),
    Input('advanced_analysis_settings_button','n_clicks'),
    State('user_settings','data'),
    prevent_initial_call=True
)
def d_input_handler(choice_d, scelta_1, scelta_2, n_click, user_settings):
    if n_click is None or n_click % 2 == 0:
        return {'display':'none'}, None, '', None,None

    if scelta_1 == 'patch' and scelta_2 == 'd' and choice_d == 'custom':
        current_d = user_settings['analysis_param']['d']
        if isinstance(current_d, str) and current_d == 'auto':
            current_d = None
        return {'display':'block'}, current_d, 'd', 0, 0.0001
    if scelta_1 == 'deconvolution' and scelta_2 == 'epsilon' and choice_d == 'custom':
        current_d = user_settings['analysis_param']['epsilon']
        if isinstance(current_d, str) and current_d == 'auto':
            current_d = None
        return {'display':'block'}, current_d, 'epsilon', 0, 1e-20

    return {'display':'none'}, None, '', None,None






@callback(Output('anal_button_div','style'),          #bottone che permette l'analisi della traccia
    Input('user_settings','data')
)
def button_handler_for_analysis_button(settings):
    param=settings['analysis_param']['param']
    if param is None:
        return {'display':'none'}
    else:
        tl,ts=param
        if any([tl is None,ts is None]):
            return {'display':'none'}
        else:
            return {'display':'block'}
        





#Gestione della checlist delle visualizzazione dei grafici:

@callback(
        Output('visualisation_choice_checklist','style'),
        Output('visualisation_choice_checklist','options'),
        Output('visualisation_choice_checklist','value'),
        Input('vis_choice_button','n_clicks'),
        State('user_settings','data'),
        prevent_initial_call=True
)

def visualisation_choice_user_handler(n_click,user_settings):
    if user_settings['analysis_param']['driver_cutoff_frequency'] is not None:
        options=[{'label':'driver','value':'driver'},
                 {'label':'filtered driver','value':'filtered driver'},
                {'label':'tonic driver','value':'tonic driver'},
                {'label':'phasic driver','value':'phasic driver'},
                {'label':'patched trace','value':'patched trace'},
                {'label':'relevant peaks','value':'relevant peaks'},
                {'label':'relevant mask','value':'relevant mask'},
                {'label':'interpeak mask','value':'interpeak mask'},
                {'label':'interpolation grid','value':'interpolation grid'},
                {'label':'phasic relevant mask','value':'phasic relevant mask'},
                {'label':'phasic relevant peaks','value':'phasic relevant peaks'},
                ]
    else:
        options=[{'label':'driver','value':'driver'},
                {'label':'tonic driver','value':'tonic driver'},
                {'label':'phasic driver','value':'phasic driver'},
                {'label':'patched trace','value':'patched trace'},
                {'label':'relevant peaks','value':'relevant peaks'},
                {'label':'relevant mask','value':'relevant mask'},
                {'label':'interpeak mask','value':'interpeak mask'},
                {'label':'interpolation grid','value':'interpolation grid'},
                {'label':'phasic relevant mask','value':'phasic relevant mask'},
                {'label':'phasic relevant peaks','value':'phasic relevant peaks'}
                ]
    if n_click is None or n_click % 2==0:
            return {'display':'none'},options,user_settings['vis_choice']   #altrimenti perde i valori
    else:
            return {'display':'block'},options,user_settings['vis_choice'] 
 



#Gestione delle tracce da salvare 
#Apertura della finestra di scelta delle tracce da salvare e le altre impostazioni di salvataggio

@callback(Output('save_on_txt_file_checklist','style'),
          Output('save_on_txt_file_checklist','options'),
          Output('save_on_txt_file_checklist','value'),

          Output('file_name_input','style'),
          Output('file_name_input','value'),

          Output('log_file_text','style'),

          Input('open_save_on_txt_choice_list_button','n_clicks'),
          State('user_settings','data'),
          prevent_initial_call=True
)

def check_list_and_input_handler(n_click,user_data):
    if n_click is None or n_click % 2 ==0:
        options=[{'label':'time','value':'time'},{'label':'trace','value':'trace'}]
        for x in user_data['vis_choice']:
            options.append({'label':x, 'value':x}) 
        return {'display':'none'},options,user_data['save_choice'],    {'display':'none'},user_data['file_to_save_name'],   {'display':'none'}
    else:
        options=[{'label':'time','value':'time'},{'label':'trace','value':'trace'}]
        for x in user_data['vis_choice']:
            options.append({'label':x, 'value':x}) 
        
        return {'display':'block'},options,user_data['save_choice'],    {'display':'block'},user_data['file_to_save_name'],     {'display':'block'}



#gestione pulsante di salvataggio: compare solo se ci sono tutte le informazioni
@callback(Output('save_on_txt_file_div','style'),
        Input('user_settings','data'),
        Input('open_save_on_txt_choice_list_button','n_clicks'),
         prevent_initial_call=True
)
def save_button_handler(data,n_click):
    if n_click is None or n_click % 2 ==0:
        return {'display':'none'}
    else: 
        contr1=data['file_to_save_name'] is None
            
        if contr1 or (isinstance(data['file_to_save_name'],str) and len(data['file_to_save_name'])==0):
            return {'display':'none'}
        else:
            if data['save_choice'] is None or len(data['save_choice'])==0:
                return {'display':'none'}
            else:
                return {'display':'block'}
    


#Gestione dell'utilizzo del filtered driver


#1) se c'è un filtered driver, compare la possibilità di scegliere
@callback(Output('filter_driver_block_div','style'),
          Input('present_traces','data'),
          prevent_initial_call=True
)
def button_handler(data):
    if data['filtered driver'] is None:
        return {'display':'none'}
    else:
        return {'display':'block'}

#feedback colore sulla scelta
@callback(Output('filter_driver_button','style'),
          Input('filter_driver_button','n_clicks'),
)

def button_color(n_click):
    if n_click is None or n_click % 2==0:
        return {'backgroundColor': 'lightcoral'}
    else:
        return {'backgroundColor': 'lightgreen'}

#SALVATAGGIO DATI
@callback(
        Output('user_settings','data'),
        Output('analyse_data_button','n_clicks'),
        State('user_settings', 'data'),   #dati dell'utente

        
        #Salvataggio nome della cartella di lavoro per dopo:
        Input('submit-button-state','n_clicks'),
        State('folder_path','value'),
        #dati iniziali:
        Input('open-button-state', 'n_clicks'),
        State('channel_selection', 'value'),
        State('skip_rows', 'value'),
        State('trace_column', 'value'),
        State('files_in_folder', 'value'),
        

        Input('save_choices','n_clicks') ,#Pulsante per i dati successivi all'apertura:
        #time settings
        State('time-settings-dropdown', 'value'),
        State('time_option_choice','value'),                                           
        State('t0_create_vector','value'),
        State('tf_create_vector','value'),
        State('sampled_frequency','value'),
        #Impostazioni filtro:
        State('filter_secondary_options','value'),
        State('filter_third_options','value'),
        Input('filter_trace_button','n_clicks'),  #Questo pulsante salva il booleano: Filter=True
        
        #Salvataggio taul_taur
        State('tl_param_input','value'),
        State('ts_param_input','value'),

        #Salvataggio advanced settings for analysys
        State('advanced_analysis_settings_1_dw','value'),
        State('advanced_analysis_settings_2_dw','value'),
        State('input_choices_advanced_analysis_settings','value'),
        State('Radio_choices_advanced_analysis_settings','value'),
        State('input_choices_advanced_analysis_settings_d','value'),
        State('button_choices_advanced_analysis_settings_im','n_clicks'),
        State('button_choices_advanced_analysis_settings_cmd','n_clicks'),


        #Salvataggio Visualisation choices
        Input('visualisation_choice_checklist','value'),


        #salvataggio use_filtered_driver
        Input('filter_driver_button','n_clicks'),


        #salvataggio savings choices
        Input('save_on_txt_file_checklist','value'),
        Input('file_name_input','value'),
        Input('log_file_text','value'),
    
        #Reset impostazioni iniziali
        Input('reset_data','n_clicks'),
        State('analyse_data_button','n_clicks'),

        prevent_initial_call=True
)
def save_params(user_param,n_surf,folder_path,n_open,channel,skiprows,trace_col,fname,
                n_save,time_sett_dropdown,time_choice,t0,tf,samplfs,
                filter_secondary_choice,filter_third_choice,n_filter,
                tl,ts,adv_settings_drdw_1_choice,adv_settings_drdw_2_choice,input_adv_anal_settings,radio_adv_anal_settings,input_for_custom_d_and_eps,n_button_adv_anal_settings_im,n_button_adv_anal_settings_cmd,
                vis_choice,
                n_clicks_use_filt_driv,
                save_choice,filename,logfile,
                res_button,analyse_n_click):
    trigger=ctx.triggered_id

    if trigger=='submit-button-state':
        user_param.update({'work_folder':folder_path})
        return user_param,analyse_n_click

    if trigger=='open-button-state':    #opening choices
        if not fname:
            return no_update,analyse_n_click

        ftype = fname.split('.')[-1].lower()

        if ftype == 'acq':
            if channel is None:
                return no_update,analyse_n_click
            user_param.update({'filetype':'acq','channel':channel})
            return user_param,analyse_n_click
            

        if ftype == 'txt' or ftype == 'csv':
            if skiprows is None:
                skiprows = 0
            user_param.update({
                'filetype': ftype,
                'skiprows': skiprows,
                'trace_column': trace_col
            })
            return user_param,analyse_n_click

    if trigger=='save_choices':       #user choices during analys
        
        if time_sett_dropdown=='time_option':   #tempo
            if time_choice=='create':   #devo salvare t0 e tf
                user_param.update({'tvec':'create','t0':t0,'tf':tf})
            elif time_choice=='fix':
                user_param.update({'tvec':'fix'})
            elif time_choice=='raw':
                user_param.update({'tvec':'raw'})

        if time_sett_dropdown=='sample_frequency':   #frequenza
            if time_choice=='auto':   #devo salvare t0 e tf
                user_param.update({'fs':'auto'})
            elif time_choice=='custom':
                user_param.update({'fs':samplfs})
       

        if filter_secondary_choice=='optimize':
            user_param.update({'cutoff_freq':'optimize'})
        elif filter_secondary_choice=='custom':
            user_param.update({'cutoff_freq':filter_third_choice})
        elif filter_secondary_choice in [4,8,16,32]:
            user_param.update({'order':filter_secondary_choice})


        analysis_param=user_param['analysis_param']
        analysis_param.update({'param':(tl,ts)})
        




        if adv_settings_drdw_1_choice=='driver_analysis':
            if adv_settings_drdw_2_choice=='correct_for_mins_duplication':
                if n_button_adv_anal_settings_cmd is None or n_button_adv_anal_settings_cmd % 2==0:
                    analysis_param.update({'correct_for_mins_duplication':False})
                else: 
                    analysis_param.update({'correct_for_mins_duplication':True})
            if adv_settings_drdw_2_choice=='include_mins':
                if n_button_adv_anal_settings_im is None or n_button_adv_anal_settings_im % 2==0:
                    analysis_param.update({'include_mins':False})
                else: 
                    analysis_param.update({'include_mins':True})
            if adv_settings_drdw_2_choice in ['driver_cutoff_frequency','delta','Interpolation_grid_spacing','toll']:
                if input_adv_anal_settings is not None:
                    analysis_param.update({adv_settings_drdw_2_choice:input_adv_anal_settings})
            if adv_settings_drdw_2_choice=='driver_filter_order':
                analysis_param.update({'driver_filter_order':radio_adv_anal_settings})
                
        if adv_settings_drdw_1_choice=='patch': 
            if adv_settings_drdw_2_choice=='d':
                if radio_adv_anal_settings=='auto':
                   analysis_param.update({'d':'auto'})
                elif radio_adv_anal_settings=='custom':
                    analysis_param.update({'d':input_for_custom_d_and_eps})
            if adv_settings_drdw_2_choice=='atol_patcher':
                analysis_param.update({'atol_patcher':input_adv_anal_settings})

        if adv_settings_drdw_1_choice=='deconvolution': 
            if adv_settings_drdw_2_choice=='epsilon':
                if radio_adv_anal_settings=='auto':
                   analysis_param.update({'epsilon':None})
                elif radio_adv_anal_settings=='custom':
                    analysis_param.update({'epsilon':input_for_custom_d_and_eps})
        user_param.update({'analysis_param':analysis_param})
        
        return user_param,analyse_n_click

    if trigger=='visualisation_choice_checklist':
        user_param.update({'vis_choice':vis_choice})
        return user_param,analyse_n_click


    if trigger == 'save_on_txt_file_checklist' or trigger == 'file_name_input':
        if filename is None or len(filename) == 0:
            user_param.update({'save_choice': save_choice, 'file_to_save_name': ''})
            return user_param,analyse_n_click

        file_to_save = filename
        if not filename.endswith('.txt'):
            file_to_save = filename + '.txt'

        user_param.update({
            'save_choice': save_choice,
            'file_to_save_name': file_to_save
        })
        return user_param,analyse_n_click
    if trigger=='log_file_text':
        if logfile == 'insert log notes' or logfile is None:
            return no_update,analyse_n_click
        else:
            user_param.update({'log_note':logfile})
            return user_param,analyse_n_click
    if trigger == 'filter_driver_button':
        analysis_param=user_param['analysis_param']
        if n_clicks_use_filt_driv is None or n_clicks_use_filt_driv % 2 ==0:
            analysis_param.update({'filter_driver':False})
        else:
            analysis_param.update({'filter_driver':True})
        user_param.update({'analysis_param':analysis_param})
        return user_param,analyse_n_click

    
    if trigger=='filter_trace_button':
        user_param.update({'filter':True})
        return user_param,analyse_n_click
    
    if trigger=='reset_data':
        user_param={'filetype': 'acq','channel': None,'skiprows': None,
            'trace_column': 'second','tvec':'raw','fs':'auto','markers_mode':'auto',
                'custom_markers':None, 'filter':False, 't0':None, 'tf':None, 'order':8, 'cutoff_freq':'optimize',
                'bounds':(1,20), 'grid_spacing':1, 'weight':100, 'skin_param':'auto', 'delimiter':' ',
                'vis_choice':['driver','tonic driver','phasic driver'],
                'save_choice':['time','trace'],
                'file_to_save_name':'file_name.txt',
                'log_note':None,
                'work_folder':None,
                'analysis_param':{'param':None,
                                  'delta':0.2,
                                  'toll':0,
                                  'Interpolation_grid_spacing':5,
                                  'driver_cutoff_frequency':None,
                                  'driver_filter_order':8,
                                  'correct_for_mins_duplication':False,
                                  'include_mins':False,
                                  'd':'auto',
                                  'atol_patcher':1e-10,
                                  'epsilon':None,
                                  'filter_driver':False
                                  }   
                }      #impostazioni di defaul
        analyse_n_click=0

        return user_param,analyse_n_click


    return no_update

    















#Grafici
@callback(
    Output('trace_plot','figure'),
    Output('driver_plot','figure'),
    Output('present_traces','data'),
    Input('user_settings','data'),
    Input('analyse_data_button','n_clicks'),
    State('files_in_folder', 'value'),
    State('folder_path', 'value'),
    State('present_traces','data'),
    Input('reset_data','n_clicks'),
    prevent_initial_call=True
)
def make_plot(User_settings,n_clicks,fname,fpath,pres_trace,reset_button):
    trigger=ctx.triggered_id
    channel = None
    if trigger=='reset_data':
        return go.Figure(), go.Figure(),present_traces.copy()
    else:
        if fname is None or fpath is None:
            return no_update, no_update, no_update
        fstring = os.path.join(fpath, fname)   #path del file
        if User_settings['channel'] is not None:
            channel = User_settings['channel'] - 1
        Data=EDA.initializer(fstring,channel=channel,
                            skiprows=User_settings['skiprows'],
                            trace_column=User_settings['trace_column'],
                            tvec=User_settings['tvec'],
                            t0=User_settings['t0'],
                            tf=User_settings['tf'],
                            filter=User_settings['filter'],
                            fs=User_settings['fs'],
                            order=User_settings['order'],
                            cutoff_freq=User_settings['cutoff_freq']
                            )    #apro il file. In teoria non serve dividere le varie possibilità. Lo fa da solo la funzione
        

        
        pres_trace.update({'trace':Data['trace']})
        
        pres_trace.update({'time':Data['t']})
        


        fig_trace=go.Figure()
        fig_driver=go.Figure()

        fig_trace.add_trace(go.Scatter(
            x=Data['t'],
            y=Data['trace'],
            mode='lines',
            name='trace'
            ))
        if len(Data['markers'])>0:  #se ho dei marker
            for t in Data['markers']:
                fig_trace.add_vline(
                x=t,
                line_color='red',
                line_dash='dash'
                )
            pres_trace.update({'markers':Data['markers']})
        fig_trace.update_layout(
                title=f'Opened trace - {fname}',
                xaxis_title='Time (s)',
                yaxis_title='Amplitude'
            )
        

        if n_clicks>0:
            analysis_param=User_settings['analysis_param']
            tl_ts_param=analysis_param['param']
            delta=analysis_param['delta']
            vectors=EDA.visualizer(Data['trace'],Data['t'],param=tl_ts_param,delta=delta,visualisation_choice=User_settings['vis_choice'],show_plot=False,include_mins=analysis_param['include_mins'],
                                correct_for_mins_duplication=analysis_param['correct_for_mins_duplication'],
                                driver_cutoff_frequency=analysis_param['driver_cutoff_frequency'],driver_filter_order=analysis_param['driver_filter_order'],filter_driver=analysis_param['filter_driver'])
        
            #vocabolario di traduzione per alcuni vettori
            trace_trad_dict={'patched trace':{'t':'patched time','signal':'patched trace','vis_mode':'lines'}}
            driver_trad_dict={
                    'driver':{'t':'time','signal':'driver','vis_mode':'lines'},
                    'trace':{'t':'time','signal':'trace','vis_mode':'lines'},
                    'filtered driver':{'t':'time','signal':'filtered driver','vis_mode':'lines'},
                    'relevant peaks':{'t':'relevant peaks times','signal':'relevant peaks heights','vis_mode':'markers'},
                    'tonic driver':{'t':'time','signal':'tonic driver','vis_mode':'lines'},
                    'phasic driver':{'t':'time','signal':'phasic driver','vis_mode':'lines'},
                    'interpolation grid':{'t':'time grid','signal':'Point to interpolate','vis_mode':'markers'},
                    'phasic relevant peaks':{'t':'phasic relevant peaks times','signal':'phasic relevant peaks heights','vis_mode':'markers'},
                    'relevant mask':{'mask':'relevant mask','signal':'driver','vis_mode':'markers'},
                    'interpeak mask':{'mask':'interpeak mask','signal':'driver','vis_mode':'markers'},
                    'phasic relevant mask':{'mask':'phasic relevant mask','signal':'phasic driver','vis_mode':'markers'}
                    }



            for vis in User_settings['vis_choice']:
                if vis=='patched trace':
                    fig_trace.add_trace(go.Scatter(
                    x=vectors[trace_trad_dict[vis]['t']],
                    y=vectors[trace_trad_dict[vis]['signal']],
                    mode=trace_trad_dict[vis]['vis_mode'],
                    name=vis
                    ))
                elif vis in ['relevant mask','interpeak mask','phasic relevant mask']:
                    fig_driver.add_trace(go.Scatter(
                        x=vectors['time'][vectors[driver_trad_dict[vis]['mask']]],  #è sempre time
                        y=vectors[driver_trad_dict[vis]['signal']][vectors[driver_trad_dict[vis]['mask']]],
                        mode=driver_trad_dict[vis]['vis_mode'],
                        name=vis
                        ))
                    

                else:
                    fig_driver.add_trace(go.Scatter(
                        x=vectors[driver_trad_dict[vis]['t']],
                        y=vectors[driver_trad_dict[vis]['signal']],
                        mode=driver_trad_dict[vis]['vis_mode'],
                        name=vis
                        ))
                    pres_trace.update({vis:vectors[driver_trad_dict[vis]['signal']]})
                    



            if len(Data['markers'])>0:  #se ho dei marker
                for t in Data['markers']:
                    fig_driver.add_vline(
                    x=t,
                    line_color='red',
                    line_dash='dash'
                    )
            fig_driver.update_layout(
                    title=f'Extracted drivers - {fname}',
                    xaxis_title='Time (s)',
                    yaxis_title='Amplitude'
                )

            



        return fig_trace,fig_driver,pres_trace


#Salvataggio dati su txt:

@callback(Output('saving_confirm_message','children'),
          Output('delayed-trigger','disabled'),
          Output('delayed-trigger','n_intervals'),
          Input('save_on_txt_file_button','n_clicks'),
          State('user_settings','data'),
          State('present_traces','data'),
          Input('delayed-trigger','n_intervals'),
          prevent_initial_call=True


)
def data_saver(n_click,user_settings,pres_trace,n_int):
    if n_int==1:
        return '',True,0
    elif n_int==0:
        data_to_save_names=user_settings['save_choice']
        data_to_save=[]
        for x in data_to_save_names:
            data_to_save.append(pres_trace[x])
        logfile=user_settings['log_note']
        if logfile is None or logfile=='insert log notes':
            logfile=None
        save_name = user_settings['file_to_save_name']
        folderpath=user_settings['work_folder']
        if folderpath is None:
            folderpath=os.getcwd()
        
        save_path = os.path.join(folderpath, save_name)
        EDA.txt_file_writer(save_path,data_to_save_names,*data_to_save,delimiter=',',auto_ordering=False,log_file=logfile)
        return 'data saved succesfully',False,0
    




    













if __name__ == '__main__':
    app.run(debug=True)
