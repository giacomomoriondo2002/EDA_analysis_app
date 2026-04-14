from dash import Dash, dcc, html,Input, Output,State, callback,no_update,ctx
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import EDA_analysis_module as EDA
import bioread
import os
import numpy as np
from fractions import Fraction
import scipy as sp
#futuri update: 1) introdurre con scipy.resample_poly la possibilità di fare resampling della traccia
#               2) sistemare il modo in cui è gestito il processing delle tracce: rendere il tutto più efficiente.
#                  dividere il processing della traccia e dei driver, compresi i dataset associati.






header='Hi user, welcome to EDA Analysis app'
text='EDA Analysis app version: alpha 2.6 This app is concived to make EDA analysis easy and intuitive'
#settings che l'utente modificherà durante le operazioni o con degli input. Questi sono i valori di default
# User_settings={'filetype': 'acq','channel': None,'skiprows': None,
#             'trace_column': 'second','tvec':'raw','fs':'auto','markers_mode':'auto',
#                 'custom_markers':None, 'filter':False, 't0':None, 'tf':None, 'order':8, 'cutoff_freq':'optimize',
#                 'bounds':(1,20), 'grid_spacing':1, 'weight':100, 'skin_param':'auto', 'delimiter':' ',
#                 'vis_choice':['driver','tonic driver','phasic driver'],
#                 'save_choice':['time','trace'],
#                 'file_to_save_name':'file_name.txt',
#                 'log_note':None,
#                 'work_folder':None,
#                 'analysis_param':{'param':None,
#                                   'delta':0.2,
#                                   'toll':0,
#                                   'Interpolation_grid_spacing':5,
#                                   'driver_cutoff_frequency':None,
#                                   'driver_filter_order':8,
#                                   'correct_for_mins_duplication':False,
#                                   'include_mins':False,
#                                   'd':'auto',
#                                   'atol_patcher':1e-10,
#                                   'epsilon':None,
#                                   'filter_driver':False
#                                   }
#                 }   

trace_settings={'filetype': 'acq','skiprows': None,
            'trace_column': 'second','tvec':'raw','fs':'auto','markers_mode':'auto',
                'custom_markers':None, 'filter':False, 't0':None, 'tf':None, 'order':8, 'cutoff_freq':'optimize',
                 'bounds':(1,20), 'grid_spacing':1, 'weight':100, 'skin_param':'auto', 'delimiter':' ','work_folder':None,'use_filtered_trace':True,
                 'resample_trace':False,'resample_frequency':None,'use_resampled_trace':False}

driver_vis_choice=['driver','tonic driver','phasic driver']
trace_vis_choice=['trace']

driver_settings={'param':None,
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
                'filter_driver':False,
                }

saving_settings={'save_choice':['time','trace'],
                'file_to_save_name':'file_name.txt',
                'log_note':None,}

present_traces={'time':None,'patched time':None,'trace':None,'filtered trace':None,'patched trace':None,
                'markers':None,'trace use':None,'resampled time':None,'time use':None,'resampled trace':None}



present_drivers={'time driver':None,'patched time driver':None,'driver':None,'filtered driver':None,'tonic driver':None,
                'phasic driver':None,'patched driver':None,'use driver':None,
                'tonic trace':None,'phasic trace':None
                }

present_grid_masks={'relevant peaks':None,'relevant peaks times':None,
                    'relevant mask':None,'relevant mask times':None,
                    'interpeak mask':None,'interpeak mask times':None,
                    'phasic relevant mask':None,'phasic relevant mask times':None,
                    'interpolation grid':None,'time grid':None,
                    'phasic relevant peaks':None,'phasic relevant peaks times':None}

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
                dcc.Store(id='trace_settings',data=trace_settings),
                dcc.Store(id='driver_settings',data=driver_settings),
                dcc.Store(id='saving_settings',data=saving_settings),
                dcc.Store(id='present_traces',data=present_traces),
                dcc.Store(id='present_drivers',data=present_drivers),
                dcc.Store(id='present_grid_masks',data=present_grid_masks),
                dcc.Store(id='trace_vis_choice',data=trace_vis_choice),
                dcc.Store(id='driver_vis_choice',data=driver_vis_choice),
                dcc.Store(id='roi_store',data={'t0':None,'tf':None}),
                dcc.Store(id='roi_mode_active',data=False),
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
                                                                                                                  {'label':'filter order','value':'filter_order'}],className='dropdown-medium'),
                                                                                                                  html.Button(id='use_filtered_trace_button',children='use filtered trace',n_clicks=0,style={'display':'none'})
                                                             ]),
                html.Div(style={'display':'none'},id='filter_trace_secondary_options',children=[dcc.RadioItems(id='filter_secondary_options',value=None,options=[])
                                                             ]),
                html.Div(children=[dcc.Input(id='filter_third_options',value=None,placeholder='insert cutoff frequency',type='number',className='input-small')],style={'display':'none'},id='filter_trace_third_options'),
                #resample trace
                html.Div(style={'display':'flex','alignItems': 'center'},children=[html.Button(children='resample trace',id='resample_trace_button',style={'display':'none'}),
                                  html.Button(children='resample trace options',id='resample_trace_options_button',n_clicks=0)]),
                html.Div(style={'display':'none'},id='resample_trace_options_div',children=[dcc.Input(placeholder='resample frequency',id='resample_input',className='input-small',type='number'),
                                                                                                                  html.Button(id='use_resampled_trace_button',children='use resampled trace',n_clicks=0)
                                                            ]),
               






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
                dcc.Checklist(id='driver_visualisation_choice_checklist',options=[{'label':'driver','value':'driver'},
                {'label':'tonic driver','value':'tonic driver'},
                {'label':'phasic driver','value':'phasic driver'},
                {'label':'patched driver','value':'patched driver'},
                {'label':'relevant peaks','value':'relevant peaks'},
                {'label':'relevant mask','value':'relevant mask'},
                {'label':'interpeak mask','value':'interpeak mask'},
                {'label':'interpolation grid','value':'interpolation grid'},
                {'label':'phasic relevant mask','value':'phasic relevant mask'},
                {'label':'phasic relevant peaks','value':'phasic relevant peaks'},
                {'label':'EDA trace (su driver)','value':'trace'},
                {'label':'filtered trace (su driver)','value':'filtered trace'},
                {'label':'tonic trace (su driver)','value':'tonic trace'},
                {'label':'phasic trace (su driver)','value':'phasic trace'}],style={'display':'none'},value=driver_vis_choice),
                dcc.Checklist(id='trace_visualisation_choice_checklist',options=[{'label':'trace','value':'trace'},
                {'label':'filtered trace','value':'filtered trace'},
                {'label':'patched trace','value':'patched trace'},
                {'label':'tonic trace','value':'tonic trace'},
                {'label':'phasic trace','value':'phasic trace'},
                ],style={'display':'none'},value=trace_vis_choice),
                html.Button(id='open_save_on_txt_choice_list_button',n_clicks=0,children='save files'),
                dcc.Input(id='file_name_input',type='text',style={'display':'none'},placeholder='file name',className='input-medium'),
                dcc.Checklist(id='save_on_txt_file_checklist',options=[{'label':'time','value':'time'}],style={'display':'none'},value=['time']),
                html.Div(id='save_on_txt_file_div',children=[html.Button(id='save_on_txt_file_button',n_clicks=0,children='confirm and save')],style={'display':'none'}),
                dcc.Textarea(id='log_file_text',style={'display':'none'},value='insert log notes')
                
                ])
                
                ]),


                html.Div([
                    html.Button('Seleziona ROI', id='roi_mode_toggle', n_clicks=0,
                                style={'display': 'inline-block'}),
                    html.Button('Applica ROI', id='apply_roi_button', n_clicks=0,
                                style={'display':'none'}),
                    html.Button('Reset ROI', id='reset_roi_button', n_clicks=0,
                                style={'display':'none'}),
                ]),
                html.Div(dcc.Loading(
                    dcc.Graph(id='combined_plot',
                              config={'scrollZoom':True,'displayModeBar':True},
                              style={'height':'800px'}),
                    className='custom-loading',
                    style={"position":"relative"},
                    overlay_style={"visibility":"visible","filter":"blur(1px)"},
                    type='circle'
                )),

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
    State('trace_settings','data'),
    prevent_initial_call=True
)
def time_settings_input(selection, nclicks,trace_param):
    if nclicks is None or nclicks % 2 == 0:
        styledrd = {'display': 'none'}
    else:
        styledrd = {'display': 'block'}

    if selection == 'time_option':
        if trace_param['filetype']=='acq':
            return [
                {'label': 'fix', 'value': 'fix'},
                {'label': 'raw', 'value': 'raw'},
                #{'label': 'create', 'value': 'create'},   Non vale per gli acq
                # {'label': 'custom array', 'value': 'custom_array'}  #questo per il momento non lo metto
            ], styledrd,trace_param['tvec']
        else:
            return [
                {'label': 'fix', 'value': 'fix'},
                {'label': 'raw', 'value': 'raw'},
                {'label': 'create', 'value': 'create'}] ,styledrd,trace_param['tvec']  #vale per i txt/csv
                # {'label': 'custom array', 'value': 'custom_array'}  #questo per il momento non lo metto

    if selection == 'sample_frequency':
        if trace_param['fs']=='auto':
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


#pulsante: usa la traccia filtrata
@callback(
        Output('use_filtered_trace_button','style'),
        Input('trace_settings','data'),
        Input('filter_trace_button_options','n_clicks'),
        prevent_initial_call=True
)
def use_filtered_trace_button(trace_settings,n_click_filter):
    if n_click_filter is None or n_click_filter % 2 ==0:
        return {'display':'none'}
    else:
        if trace_settings['use_filtered_trace']:
            return {'display':'block','backgroundColor':'lightgreen'}
        else:
            return{'display':'block','backgroundColor':'lightcoral'}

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
        State('trace_settings', 'data'),
        prevent_initial_call=True
)
def open_filter_choice(nclick,choice,trace_settings):
    if choice=='cutoff_frequency':
        if nclick is None or nclick % 2==0:
            return {'display':'none'},trace_settings['cutoff_freq'],[]
        else: 
            if isinstance(trace_settings['cutoff_freq'],str) and trace_settings['cutoff_freq']=='optimize':
                val='optimize'
            else: 
                val='custom'
            return {'display':'block'},val,[{'label':'optimize cutoff frequency','value':'optimize'},
                                                                     {'label':'custom','value':'custom'}]
    elif choice=='filter_order':
        if nclick is None or nclick % 2==0:
            return {'display':'none'},trace_settings['order'],[]
        else: 
            return {'display':'block'},trace_settings['order'],[{'label':'4','value':4},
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
        State('trace_settings','data'),
        prevent_initial_call=True
)

def open_filter_third_choice(nclick,choice,trace_settings):
    if choice=='custom':
        if nclick is None or nclick % 2==0:
            return {'display':'none'},None
        else: 
            if isinstance(trace_settings['cutoff_freq'],(float,int)):
                val=trace_settings['cutoff_freq']
            elif trace_settings['cutoff_freq']=='optimize':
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
          State('trace_settings','data'),
          State('driver_settings','data'),
          prevent_initial_call=True
)
def open_advanced_settings_input_manager(scelte_campi_2,scelte_campi_1,n_click,n_click_button_2,n_click_button_3,
                                         trace_settings,driver_settings):
    anal_param=driver_settings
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
    State('driver_settings','data'),
    prevent_initial_call=True
)
def d_input_handler(choice_d, scelta_1, scelta_2, n_click, driver_settings):
    if n_click is None or n_click % 2 == 0:
        return {'display':'none'}, None, '', None,None

    if scelta_1 == 'patch' and scelta_2 == 'd' and choice_d == 'custom':
        current_d = driver_settings['d']
        if isinstance(current_d, str) and current_d == 'auto':
            current_d = None
        return {'display':'block'}, current_d, 'd', 0, 0.0001
    if scelta_1 == 'deconvolution' and scelta_2 == 'epsilon' and choice_d == 'custom':
        current_d = driver_settings['epsilon']
        if isinstance(current_d, str) and current_d == 'auto':
            current_d = None
        return {'display':'block'}, current_d, 'epsilon', 0, 1e-20

    return {'display':'none'}, None, '', None,None






@callback(Output('anal_button_div','style'),          #bottone che permette l'analisi della traccia
    Input('driver_settings','data')
)
def button_handler_for_analysis_button(settings):
    param=settings['param']
    if param is None:
        return {'display':'none'}
    else:
        tl,ts=param
        if any([tl is None,ts is None]):
            return {'display':'none'}
        else:
            return {'display':'block'}
        





#Gestione della checlist delle visualizzazione dei grafici:

#Traccia

@callback(
        Output('trace_visualisation_choice_checklist','style'),
        Output('trace_visualisation_choice_checklist','options'),
        Output('trace_visualisation_choice_checklist','value'),
        Input('vis_choice_button','n_clicks'),
        Input('filter_trace_button','n_clicks'),
        Input('resample_trace_button','n_clicks'),
        State('trace_vis_choice','data'),
        State('present_traces','data'),
        State('present_drivers','data'),
        prevent_initial_call=True
)

def trace_visualisation_choice_user_handler(n_click,n_filter,n_resample,trace_vis_choice,
                                            present_traces,present_drivers):
    available = {
        'trace': True,
        'patched trace': present_traces is not None and present_traces.get('patched trace') is not None,
        'filtered trace': present_traces is not None and present_traces.get('filtered trace') is not None,
        'resampled trace': present_traces is not None and present_traces.get('resampled trace') is not None,
        'tonic trace': present_drivers is not None and present_drivers.get('tonic trace') is not None,
        'phasic trace': present_drivers is not None and present_drivers.get('phasic trace') is not None,
    }
    option_order = ['trace', 'patched trace', 'filtered trace',
                    'resampled trace', 'tonic trace', 'phasic trace']
    options = [
        {'label': opt, 'value': opt, 'disabled': not available[opt]}
        for opt in option_order
    ]
    valid_values = [opt for opt in (trace_vis_choice or []) if available.get(opt, False)]
    if n_click is None or n_click % 2==0:
            return {'display':'none'},options,valid_values
    else:
            return {'display':'block'},options,valid_values
 
#driver
@callback(
        Output('driver_visualisation_choice_checklist','style'),
        Output('driver_visualisation_choice_checklist','options'),
        Output('driver_visualisation_choice_checklist','value'),
        Input('vis_choice_button','n_clicks'),
        State('driver_settings','data'),
        State('driver_vis_choice','data'),
        State('present_traces','data'),
        State('present_drivers','data'),
       
        prevent_initial_call=True
)

def driver_visualisation_choice_user_handler(n_click,driver_settings,driver_vis_choice,
                                             present_traces,present_drivers):
    if driver_settings['driver_cutoff_frequency'] is not None:
        options=[{'label':'driver','value':'driver'},
                 {'label':'filtered driver','value':'filtered driver'},
                {'label':'tonic driver','value':'tonic driver'},
                {'label':'phasic driver','value':'phasic driver'},
                {'label':'patched driver','value':'patched driver'},
                {'label':'relevant peaks','value':'relevant peaks'},
                {'label':'relevant mask','value':'relevant mask'},
                {'label':'interpeak mask','value':'interpeak mask'},
                {'label':'interpolation grid','value':'interpolation grid'},
                {'label':'phasic relevant mask','value':'phasic relevant mask'},
                {'label':'phasic relevant peaks','value':'phasic relevant peaks'},
                {'label':'EDA trace (su driver)','value':'trace'}]
    else:
        options=[{'label':'driver','value':'driver'},
                {'label':'tonic driver','value':'tonic driver'},
                {'label':'phasic driver','value':'phasic driver'},
                {'label':'patched driver','value':'patched driver'},
                {'label':'relevant peaks','value':'relevant peaks'},
                {'label':'relevant mask','value':'relevant mask'},
                {'label':'interpeak mask','value':'interpeak mask'},
                {'label':'interpolation grid','value':'interpolation grid'},
                {'label':'phasic relevant mask','value':'phasic relevant mask'},
                {'label':'phasic relevant peaks','value':'phasic relevant peaks'},
                {'label':'EDA trace (su driver)','value':'trace'}]

    options.append({'label':'filtered trace (su driver)','value':'filtered trace'})
    options.append({'label':'tonic trace (su driver)','value':'tonic trace'})
    options.append({'label':'phasic trace (su driver)','value':'phasic trace'})

    availability_map = {
        'driver': present_drivers is not None and present_drivers.get('driver') is not None,
        'filtered driver': present_drivers is not None and present_drivers.get('filtered driver') is not None,
        'tonic driver': present_drivers is not None and present_drivers.get('tonic driver') is not None,
        'phasic driver': present_drivers is not None and present_drivers.get('phasic driver') is not None,
        'patched driver': present_drivers is not None and present_drivers.get('patched driver') is not None,
        'relevant peaks': present_drivers is not None and present_drivers.get('driver') is not None,
        'relevant mask': present_drivers is not None and present_drivers.get('driver') is not None,
        'interpeak mask': present_drivers is not None and present_drivers.get('driver') is not None,
        'interpolation grid': present_drivers is not None and present_drivers.get('driver') is not None,
        'phasic relevant mask': present_drivers is not None and present_drivers.get('phasic driver') is not None,
        'phasic relevant peaks': present_drivers is not None and present_drivers.get('phasic driver') is not None,
        'trace': present_traces is not None and present_traces.get('trace') is not None,
        'filtered trace': present_traces is not None and present_traces.get('filtered trace') is not None,
        'tonic trace': present_drivers is not None and present_drivers.get('tonic trace') is not None,
        'phasic trace': present_drivers is not None and present_drivers.get('phasic trace') is not None,
    }
    options = [
        {**opt, 'disabled': not availability_map.get(opt['value'], False)}
        for opt in options
    ]
    valid_values = [opt for opt in (driver_vis_choice or []) if availability_map.get(opt, False)]

    if n_click is None or n_click % 2==0:
            return {'display':'none'},options,valid_values
    else:
            return {'display':'block'},options,valid_values
 


#Gestione delle tracce da salvare 
#Apertura della finestra di scelta delle tracce da salvare e le altre impostazioni di salvataggio

@callback(
    Output('save_on_txt_file_checklist', 'style'),
    Output('save_on_txt_file_checklist', 'options'),
    Output('save_on_txt_file_checklist', 'value'),

    Output('file_name_input', 'style'),
    Output('file_name_input', 'value'),

    Output('log_file_text', 'style'),

    Input('open_save_on_txt_choice_list_button', 'n_clicks'),
    State('present_traces', 'data'),
    State('present_drivers', 'data'),
    State('present_grid_masks', 'data'),
    State('saving_settings', 'data'),
    prevent_initial_call=True
)
def check_list_and_input_handler(n_click, present_traces, present_drivers, present_grid_masks,saving_settings):
    options = [{'label': 'original time', 'value': 'time'},{'label':'time','value':'time use'},
                {'label':'patch time','value':'patched time'}]   #usiamo il tempo che si sta utilizzando al momento e il tempo originale
    if present_traces['resampled time'] is not None:
        options.append({'label':'resampled time','value':'resampled time'})  #se c'è lo metto
    if present_traces['markers'] is not None:
        options.append({'label':'markers','value':'markers'})

    # opzioni salvataggio della traccia
    trace_save = ['trace','patched trace']
    if present_traces['resampled time'] is not None:    #aggiunte
        trace_save.append('resampled trace') #se c'è lo metto
    if present_traces['filtered trace'] is not None:
        trace_save.append('filtered trace')
   
    for x in trace_save:
        options.append({'label': x, 'value': x})

    # opzioni salvataggio dei driver
    driver_save = [
        'driver', 'tonic driver', 'phasic driver',
        'patched driver', 
    ]

    if present_drivers['filtered driver'] is not None: #ho il driver filtrato
        driver_save.append('filtered driver')
    for x in driver_save:
        options.append({'label': x, 'value': x})

    #opzioni salvataggio machere
    mask_save=['relevant peaks','relevant peaks times', 'relevant mask','relevant mask times',
        'interpeak mask','interpeak mask times', 'interpolation grid','interpolation grid times']
    if present_grid_masks['phasic relevant mask'] is not None:
        mask_save.append('phasic relevant mask')
        mask_save.append('phasic relevant mask times')
    if present_grid_masks['phasic relevant peaks'] is not None:
        mask_save.append('phasic relevant peaks')
        mask_save.append('phasic relevant peaks times')

        for x in mask_save:
            options.append({'label': x, 'value': x})

    # rimuovo eventuali duplicati mantenendo l'ordine
    seen = set()
    clean_options = []
    for opt in options:
        if opt['value'] not in seen:
            clean_options.append(opt)
            seen.add(opt['value'])

    current_value = saving_settings.get('save_choice', ['time', 'trace'])
    current_filename = saving_settings.get('file_to_save_name', 'file_name.txt')

    if n_click is None or n_click % 2 == 0:
        return (
            {'display': 'none'},
            clean_options,
            current_value,
            {'display': 'none'},
            current_filename,
            {'display': 'none'}
        )
    else:
        return (
            {'display': 'block'},
            clean_options,
            current_value,
            {'display': 'block'},
            current_filename,
            {'display': 'block'}
        )



#gestione pulsante di salvataggio: compare solo se ci sono tutte le informazioni
@callback(Output('save_on_txt_file_div','style'),
        Input('saving_settings','data'),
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
          Input('present_drivers','data'),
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
    



#Gestione resampling 
#aprtura impostazioni
@callback(Output('resample_trace_options_div','style'),
          Input('resample_trace_options_button','n_clicks'),
          prevent_initial_call=True
)
def resample_div(n_click):
    if n_click is None or n_click % 2 == 0:
        return {'display':'none'}
    else:
        return {'display':'block'}
    
#gestione del value di quell'input
@callback(Output('resample_input','value'),
          State('trace_settings','data'),
          Input('resample_trace_options_button','n_clicks'),
          prevent_initial_call=True
          )

def resample_input_value(trace_settings,n_cl):
    return trace_settings.get('resample_frequency')

#colore bottone
@callback(Output('use_resampled_trace_button','style'),
          Input('trace_settings','data'),
          prevent_inital_call=True
)

def button_color(trace_settings):
    if trace_settings.get('use_resampled_trace'):
        return {'backgroundColor': 'lightgreen'}
    else:
        return {'backgroundColor': 'lightcoral'}
#comparsa scomparsa del pulsante per fare il resampling
@callback(Output('resample_trace_button','style'),
          Input('trace_settings','data')
)
def resample_button_handler(trace_settings):
    if trace_settings.get('resample_frequency') is None:
        return {'display':'none'}
    else:
        return {'display':'block'}








#SALVATAGGIO DATI
@callback(
        Output('trace_settings','data'),
        Output('driver_settings','data'),
        Output('saving_settings','data'),
        Output('analyse_data_button','n_clicks'),
        Output('driver_vis_choice','data'),
        Output('trace_vis_choice','data'),

        State('trace_settings','data'),
        State('driver_settings','data'),
        State('saving_settings','data'),   #dati dell'utente

        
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
        Input('use_filtered_trace_button','n_clicks'),  #questo dice di usare il driver filtrato nelle analisi
        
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
        Input('trace_visualisation_choice_checklist','value'),
        Input('driver_visualisation_choice_checklist','value'),


        #salvataggio use_filtered_driver
        Input('filter_driver_button','n_clicks'),


        #salvataggio savings choices
        Input('save_on_txt_file_checklist','value'),
        Input('file_name_input','value'),
        Input('log_file_text','value'),
    
        #Reset impostazioni iniziali
        Input('reset_data','n_clicks'),
        State('analyse_data_button','n_clicks'),


        #salvataggio resample frequency
        Input('resample_trace_button','n_clicks'),
        State('resample_input','value'),
        Input('use_resampled_trace_button','n_clicks'),


        prevent_initial_call=True
)
def save_params(trace_settings,driver_settings,saving_settings,
                n_surf,folder_path,n_open,channel,skiprows,trace_col,fname,
                n_save,time_sett_dropdown,time_choice,t0,tf,samplfs,
                filter_secondary_choice,filter_third_choice,n_filter,n_use_filter,
                tl,ts,adv_settings_drdw_1_choice,adv_settings_drdw_2_choice,input_adv_anal_settings,radio_adv_anal_settings,input_for_custom_d_and_eps,n_button_adv_anal_settings_im,n_button_adv_anal_settings_cmd,
                trace_vis_choice_check,driver_vis_choice_check,
                n_clicks_use_filt_driv,
                save_choice,filename,logfile,
                res_button,analyse_n_click,
                n_resample_trace,resample_frequency,n_use_resampled_trace):
    trigger=ctx.triggered_id

    if trigger=='submit-button-state':
        trace_settings.update({'work_folder':folder_path})
        return trace_settings,no_update,no_update,analyse_n_click,no_update,no_update

    if trigger=='open-button-state':    #opening choices
        if not fname:
            return no_update,no_update,no_update,0,no_update,no_update

        ftype = fname.split('.')[-1].lower()

        if ftype == 'acq':
            if channel is None:
                return no_update,no_update,no_update,0,no_update,no_update
            trace_settings.update({'filetype':'acq','channel':channel})
            return trace_settings,no_update,no_update,0,no_update,no_update


        if ftype == 'txt' or ftype == 'csv':
            if skiprows is None:
                skiprows = 0
            trace_settings.update({
                'filetype': ftype,
                'skiprows': skiprows,
                'trace_column': trace_col
            })
            return trace_settings,no_update,no_update,0,no_update,no_update

    if trigger=='save_choices':       #user choices during analys
        
        if time_sett_dropdown=='time_option':   #tempo
            if time_choice=='create':   #devo salvare t0 e tf
                trace_settings.update({'tvec':'create','t0':t0,'tf':tf})
            elif time_choice=='fix':
                trace_settings.update({'tvec':'fix'})
            elif time_choice=='raw':
                trace_settings.update({'tvec':'raw'})

        if time_sett_dropdown=='sample_frequency':   #frequenza
            if time_choice=='auto':   #devo salvare t0 e tf
                trace_settings.update({'fs':'auto'})
            elif time_choice=='custom':
                trace_settings.update({'fs':samplfs})
       

        if filter_secondary_choice=='optimize':
            trace_settings.update({'cutoff_freq':'optimize'})
        elif filter_secondary_choice=='custom':
            trace_settings.update({'cutoff_freq':filter_third_choice})
        elif filter_secondary_choice in [4,8,16,32]:
            trace_settings.update({'order':filter_secondary_choice})


        
        driver_settings.update({'param':(tl,ts)})
        




        if adv_settings_drdw_1_choice=='driver_analysis':
            if adv_settings_drdw_2_choice=='correct_for_mins_duplication':
                if n_button_adv_anal_settings_cmd is None or n_button_adv_anal_settings_cmd % 2==0:
                    driver_settings.update({'correct_for_mins_duplication':False})
                else: 
                    driver_settings.update({'correct_for_mins_duplication':True})
            if adv_settings_drdw_2_choice=='include_mins':
                if n_button_adv_anal_settings_im is None or n_button_adv_anal_settings_im % 2==0:
                    driver_settings.update({'include_mins':False})
                else: 
                    driver_settings.update({'include_mins':True})
            if adv_settings_drdw_2_choice in ['driver_cutoff_frequency','delta','Interpolation_grid_spacing','toll']:
                if input_adv_anal_settings is not None:
                    driver_settings.update({adv_settings_drdw_2_choice:input_adv_anal_settings})
            if adv_settings_drdw_2_choice=='driver_filter_order':
                driver_settings.update({'driver_filter_order':radio_adv_anal_settings})
                
        if adv_settings_drdw_1_choice=='patch': 
            if adv_settings_drdw_2_choice=='d':
                if radio_adv_anal_settings=='auto':
                   driver_settings.update({'d':'auto'})
                elif radio_adv_anal_settings=='custom':
                    driver_settings.update({'d':input_for_custom_d_and_eps})
            if adv_settings_drdw_2_choice=='atol_patcher':
                driver_settings.update({'atol_patcher':input_adv_anal_settings})

        if adv_settings_drdw_1_choice=='deconvolution': 
            if adv_settings_drdw_2_choice=='epsilon':
                if radio_adv_anal_settings=='auto':
                   driver_settings.update({'epsilon':None})
                elif radio_adv_anal_settings=='custom':
                    driver_settings.update({'epsilon':input_for_custom_d_and_eps})

        trace_settings.update({'resample_frequency':resample_frequency})
        
        
        return trace_settings,driver_settings,no_update,analyse_n_click,no_update,no_update

    if trigger=='trace_visualisation_choice_checklist':
        return no_update,no_update,no_update,analyse_n_click,no_update,trace_vis_choice_check

    if trigger=='driver_visualisation_choice_checklist':
        return no_update,no_update,no_update,analyse_n_click,driver_vis_choice_check,no_update


    if trigger == 'save_on_txt_file_checklist' or trigger == 'file_name_input':
        if filename is None or len(filename) == 0:
            saving_settings.update({'save_choice': save_choice, 'file_to_save_name': ''})
            return no_update,no_update,saving_settings,analyse_n_click,no_update,no_update

        file_to_save = filename
        if not filename.endswith('.txt'):
            file_to_save = filename + '.txt'

        saving_settings.update({
            'save_choice': save_choice,
            'file_to_save_name': file_to_save
        })
        return no_update,no_update,saving_settings,analyse_n_click,no_update,no_update
    if trigger=='log_file_text':
        if logfile == 'insert log notes' or logfile is None:
            return no_update, no_update, no_update, analyse_n_click, no_update, no_update
        else:
            saving_settings.update({'log_note':logfile})
            return no_update,no_update,saving_settings,analyse_n_click,no_update,no_update
    if trigger == 'filter_driver_button':
        
        if n_clicks_use_filt_driv is None or n_clicks_use_filt_driv % 2 ==0:
            driver_settings.update({'filter_driver':False})
        else:
            driver_settings.update({'filter_driver':True})
        
        return no_update,driver_settings,no_update,analyse_n_click,no_update,no_update

    
    if trigger=='filter_trace_button':
        trace_settings.update({'filter':True})
        return trace_settings,no_update,no_update,analyse_n_click,no_update,no_update
    if trigger=='use_filtered_trace_button':
        if n_use_filter is None or n_use_filter %2 ==0:
            trace_settings.update({'use_filtered_trace':True})
        else:
             trace_settings.update({'use_filtered_trace':False})
        return trace_settings,no_update,no_update,analyse_n_click,no_update,no_update

            
        
    
    if trigger=='reset_data':
        trace_settings={'filetype': 'acq','skiprows': None,
            'trace_column': 'second','tvec':'raw','fs':'auto','markers_mode':'auto',
                'custom_markers':None, 'filter':False, 't0':None, 'tf':None, 'order':8, 'cutoff_freq':'optimize',
                 'bounds':(1,20), 'grid_spacing':1, 'weight':100, 'skin_param':'auto', 'delimiter':' ','work_folder':None,'use_filtered_trace':True,
                 'resample_trace':False,'resample_frequency':None,'use_resampled_trace':False}

        driver_settings={'param':None,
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
                        'filter_driver':False,
                        }

        saving_settings={'save_choice':['time','trace'],
                        'file_to_save_name':'file_name.txt',
                        'log_note':None,}

        

        analyse_n_click=0

        return trace_settings,driver_settings,saving_settings,analyse_n_click,no_update,no_update
    
    if trigger=='resample_trace_button':
        trace_settings.update({'resample_trace':True})
        return trace_settings,no_update,no_update,analyse_n_click,no_update,no_update
    if trigger=='use_resampled_trace_button':
        if n_use_resampled_trace is None or n_use_resampled_trace %2 ==0:
            trace_settings.update({'use_resampled_trace':False})
        else:
             trace_settings.update({'use_resampled_trace':True})
        return trace_settings,no_update,no_update,analyse_n_click,no_update,no_update

    return no_update,no_update,no_update,analyse_n_click,no_update,no_update

    


# calcolo della traccia:
def _empty_present_traces():
    return {
        'time': None,
        'patched time': None,
        'trace': None,
        'filtered trace': None,
        'patched trace': None,
        'markers': None,
        'trace use': None,
        'resampled time': None,
        'time use': None,
        'resampled trace': None,
        'time analysis': None,   # extended pre-ROI + ROI window for convolution warm-up
        'trace analysis': None,  # EDA signal on the same window
        'warmup_secs': 0.0       # seconds of pre-ROI signal available (0 when no ROI active)
    }


def _normalize_roi_bounds(roi_store):
    if roi_store is None:
        return None
    t0_roi = roi_store.get('t0')
    tf_roi = roi_store.get('tf')
    if t0_roi is None or tf_roi is None:
        return None
    t0_roi = float(t0_roi)
    tf_roi = float(tf_roi)
    if tf_roi < t0_roi:
        t0_roi, tf_roi = tf_roi, t0_roi
    return t0_roi, tf_roi


def _crop_time_series(time_vec, signal_vec, roi_bounds):
    time_arr = np.asarray(time_vec, dtype=float)
    signal_arr = np.asarray(signal_vec)
    if roi_bounds is None:
        return time_arr, signal_arr

    t0_roi, tf_roi = roi_bounds
    mask = (time_arr >= t0_roi) & (time_arr <= tf_roi)
    if not np.any(mask):
        return time_arr, signal_arr
    return time_arr[mask], signal_arr[mask]


def _crop_markers(markers, roi_bounds):
    if markers is None:
        return []
    markers_arr = np.asarray(markers, dtype=float)
    if markers_arr.size == 0 or roi_bounds is None:
        return markers_arr.tolist()
    t0_roi, tf_roi = roi_bounds
    return markers_arr[(markers_arr >= t0_roi) & (markers_arr <= tf_roi)].tolist()


def _build_present_traces(trace_settings, driver_settings, fstring, roi_store=None):
    channel = None
    if 'channel' in trace_settings and trace_settings['channel'] is not None:
        channel = trace_settings['channel'] - 1

    data = EDA.initializer(
        fstring,
        channel=channel,
        skiprows=trace_settings['skiprows'],
        trace_column=trace_settings['trace_column'],
        tvec=trace_settings['tvec'],
        t0=trace_settings['t0'],
        tf=trace_settings['tf'],
        filter=trace_settings['filter'],
        fs=trace_settings['fs'],
        order=trace_settings['order'],
        cutoff_freq=trace_settings['cutoff_freq'],
    )

    roi_bounds = _normalize_roi_bounds(roi_store)
    time_arr, trace_arr = _crop_time_series(data['t'], data['trace'], roi_bounds)
    markers = _crop_markers(data.get('markers', []), roi_bounds)

    present_traces = _empty_present_traces()
    present_traces.update({
        'time': time_arr.tolist(),
        'markers': markers
    })

    if trace_settings['filter']:
        # Load raw (unfiltered) trace separately so 'trace' always stores the original signal
        data_raw = EDA.initializer(
            fstring,
            channel=channel,
            skiprows=trace_settings['skiprows'],
            trace_column=trace_settings['trace_column'],
            tvec=trace_settings['tvec'],
            t0=trace_settings['t0'],
            tf=trace_settings['tf'],
            filter=False,
            fs=trace_settings['fs'],
        )
        _, raw_trace_arr = _crop_time_series(data_raw['t'], data_raw['trace'], roi_bounds)
        present_traces.update({
            'trace': raw_trace_arr.tolist(),
            'filtered trace': trace_arr.tolist()
        })
    else:
        present_traces.update({
            'trace': trace_arr.tolist(),
            'filtered trace': None
        })

    if trace_settings['use_filtered_trace'] and present_traces['filtered trace'] is not None:
        trace_use = np.asarray(present_traces['filtered trace'], dtype=float)
    else:
        trace_use = np.asarray(present_traces['trace'], dtype=float)
    time_use = np.asarray(present_traces['time'], dtype=float)

    present_traces.update({
        'trace use': trace_use.tolist(),
        'time use': time_use.tolist()
    })

    tpatch, tracepatch, t0, tf = EDA.patcher(
        trace_use,
        time_use,
        d=driver_settings['d'],
        atol=driver_settings.get('atol_patcher', 1e-10)
    )
    present_traces.update({
        'patched time': tpatch.tolist(),
        'patched trace': tracepatch.tolist()
    })

    if trace_settings['resample_trace'] and trace_settings['resample_frequency'] is not None:
        fs_new = float(trace_settings['resample_frequency'])
        fs_old = data['fs']
        ratio = Fraction(fs_new / fs_old).limit_denominator()
        up = ratio.numerator
        down = ratio.denominator
        y_patch = sp.signal.resample_poly(tracepatch, up, down)
        t_new_patch = tpatch[0] + np.arange(len(y_patch)) / fs_new
        t0_new_ind, tf_new_ind = EDA.best_index_finder(t_new_patch, t0, tf)
        y = y_patch[t0_new_ind:tf_new_ind + 1]
        t_new = t_new_patch[t0_new_ind:tf_new_ind + 1] - t_new_patch[t0_new_ind] + time_use[0]
        if roi_bounds is not None:
            t_new, y = _crop_time_series(t_new, y, roi_bounds)
        present_traces.update({
            'resampled trace': y.tolist(),
            'resampled time': t_new.tolist()
        })

    if trace_settings['use_resampled_trace'] and present_traces.get('resampled trace') is not None:
        present_traces.update({
            'trace use': present_traces['resampled trace'],
            'time use': present_traces['resampled time']
        })

    # Warm-up extension: store pre-ROI + ROI signal for convolution warm-up in driver_extractor.
    # data['t'] and data['trace'] are the full (pre-crop) arrays loaded from disk.
    tau_l = (driver_settings.get('param') or [None])[0]
    if roi_bounds is not None and tau_l is not None:
        full_time = np.asarray(data['t'], dtype=float)
        full_trace = np.asarray(data['trace'], dtype=float)
        t0_roi_wb, tf_roi_wb = roi_bounds
        warmup_target = 5.0 * float(tau_l)
        t_analysis_start = max(float(full_time[0]), t0_roi_wb - warmup_target)
        mask_analysis = (full_time >= t_analysis_start) & (full_time <= tf_roi_wb)
        present_traces['time analysis'] = full_time[mask_analysis].tolist()
        present_traces['trace analysis'] = full_trace[mask_analysis].tolist()
        present_traces['warmup_secs'] = float(t0_roi_wb - t_analysis_start)
    else:
        present_traces['time analysis'] = None
        present_traces['trace analysis'] = None
        present_traces['warmup_secs'] = 0.0

    return present_traces


@callback(
    Output('present_traces','data'),
    State('present_traces','data'),
    Input('trace_settings','data'),
    State('files_in_folder', 'value'),
    State('folder_path', 'value'),
    Input('reset_data','n_clicks'),
    State('driver_settings','data'),
    Input('apply_roi_button', 'n_clicks'),
    Input('reset_roi_button', 'n_clicks'),
    State('roi_store', 'data'),
    prevent_initial_call=True
)
def trace_extractor(present_traces, trace_settings, files_in_folder, folder_path, reset_n_click, driver_settings,
                    n_apply_roi, n_reset_roi, roi_store):
    trigger = ctx.triggered_id

    if trigger == 'reset_data':
        return _empty_present_traces()

    if files_in_folder is None or folder_path is None:
        return no_update

    fstring = os.path.join(folder_path, files_in_folder)

    # Percorso veloce per apply_roi_button: crop dei dati in memoria, nessun accesso al disco.
    # time use è sempre una fetta uniforme del vettore originale, quindi patcher() non ha
    # problemi di uniformità. Il fix floating-point in patcher() (guardia Codex) rimane
    # come protezione aggiuntiva per edge case indipendenti dall'approccio ROI.
    if trigger == 'apply_roi_button':
        if roi_store is None or roi_store.get('t0') is None:
            return no_update
        t0_roi = float(roi_store['t0'])
        tf_roi = float(roi_store['tf'])

        def _crop(arr_list, mask):
            arr = np.array(arr_list)
            return arr[mask].tolist() if len(arr) == len(mask) else arr_list

        time_arr = np.array(present_traces['time'])

        # Extract warm-up window BEFORE cropping; time_arr is still the full (pre-crop) vector.
        tau_l = (driver_settings.get('param') or [None])[0] if driver_settings else None
        raw_trace = present_traces.get('trace')
        if tau_l is not None and raw_trace is not None:
            raw_trace_arr = np.array(raw_trace)
            if len(raw_trace_arr) == len(time_arr):
                warmup_target = 5.0 * float(tau_l)
                t_analysis_start = max(float(time_arr[0]), t0_roi - warmup_target)
                mask_analysis = (time_arr >= t_analysis_start) & (time_arr <= tf_roi)
                present_traces['time analysis'] = time_arr[mask_analysis].tolist()
                present_traces['trace analysis'] = raw_trace_arr[mask_analysis].tolist()
                present_traces['warmup_secs'] = float(t0_roi - t_analysis_start)
            else:
                present_traces['time analysis'] = None
                present_traces['trace analysis'] = None
                present_traces['warmup_secs'] = 0.0
        else:
            present_traces['time analysis'] = None
            present_traces['trace analysis'] = None
            present_traces['warmup_secs'] = 0.0

        mask_orig = (time_arr >= t0_roi) & (time_arr <= tf_roi)
        for key in ['time', 'trace', 'filtered trace']:
            if present_traces.get(key) is not None:
                present_traces[key] = _crop(present_traces[key], mask_orig)

        if present_traces.get('patched time') is not None:
            patch_arr = np.array(present_traces['patched time'])
            mask_patch = (patch_arr >= t0_roi) & (patch_arr <= tf_roi)
            for key in ['patched time', 'patched trace']:
                if present_traces.get(key) is not None:
                    present_traces[key] = _crop(present_traces[key], mask_patch)

        if present_traces.get('resampled time') is not None:
            rs_arr = np.array(present_traces['resampled time'])
            mask_rs = (rs_arr >= t0_roi) & (rs_arr <= tf_roi)
            for key in ['resampled time', 'resampled trace']:
                if present_traces.get(key) is not None:
                    present_traces[key] = _crop(present_traces[key], mask_rs)

        if trace_settings['use_filtered_trace'] and present_traces.get('filtered trace') is not None:
            present_traces['trace use'] = present_traces['filtered trace']
        else:
            present_traces['trace use'] = present_traces['trace']
        present_traces['time use'] = present_traces['time']
        return present_traces

    # Per trace_settings e reset_roi_button: ricarica dal disco tramite _build_present_traces().
    # reset_roi_button passa roi_store=None → nessun crop.
    # trace_settings con ROI attiva → crop viene applicato dentro _build_present_traces().
    if trigger in ['trace_settings', 'reset_roi_button']:
        effective_roi = None if trigger == 'reset_roi_button' else roi_store
        return _build_present_traces(trace_settings, driver_settings, fstring, effective_roi)

    return no_update
        
        
       
#calcolo del driver e maschere

@callback(
    Output('present_drivers', 'data'),
    Output('present_grid_masks', 'data'),
    State('present_drivers', 'data'),
    Input('present_traces', 'data'),
    State('present_grid_masks', 'data'),
    Input('analyse_data_button', 'n_clicks'),
    Input('driver_settings', 'data'),
    State('driver_vis_choice', 'data'),
    Input('reset_data', 'n_clicks')
)
def driver_extractor(present_drivers, present_traces, present_grid_masks,
                     n_analyse_button, driver_settings, driver_vis_choice, reset_data):
    trigger = ctx.triggered_id

    if n_analyse_button == 0:
        return no_update, no_update

    elif trigger == 'reset_data':
        return (
            {
                'time driver': None,
                'patched time driver': None,
                'driver': None,
                'filtered driver': None,
                'tonic driver': None,
                'phasic driver': None,
                'patched driver': None,
                'use driver': None,
                'tonic trace': None,
                'phasic trace': None,
                'tonic reliability t': None
            },
            {
                'relevant peaks': None,
                'relevant peaks times': None,
                'relevant mask': None,
                'relevant mask times': None,
                'interpeak mask': None,
                'interpeak mask times': None,
                'phasic relevant mask': None,
                'phasic relevant mask times': None,
                'interpolation grid': None,
                'time grid': None,
                'phasic relevant peaks': None,
                'phasic relevant peaks times': None
            }
        )

    elif trigger in ['analyse_data_button', 'present_traces', 'driver_settings']:
        if present_traces is None or present_traces['trace use'] is None or present_traces['time use'] is None:
            return no_update, no_update

        tl_ts_param = driver_settings['param']
        delta = driver_settings['delta']

        if driver_settings['driver_cutoff_frequency'] is None:
            calculate = [
                'driver', 'tonic driver', 'phasic driver', 'patched driver',
                'relevant peaks', 'relevant mask', 'interpeak mask', 'interpolation grid',
                'phasic relevant mask', 'phasic relevant peaks'
            ]
        else:
            calculate = [
                'driver', 'filtered driver', 'tonic driver', 'phasic driver', 'patched driver',
                'relevant peaks', 'relevant mask', 'interpeak mask', 'interpolation grid',
                'phasic relevant mask', 'phasic relevant peaks'
            ]

        # Shift time to start at 0: fixes patcher() when tvec[0] > 0 (ROI not at t=0).
        # In patcher, tf = l0 + tvec[-1] uses the absolute end time, so
        # regdriverpatch[start:stop+1] would be tvec[0]/dt samples too long when
        # tvec[0] > 0. Shifting to 0 makes tf-t0 = duration = len(tvec)-1 samples. ✓
        time_use_arr = np.array(present_traces['time use'], dtype=float)
        t_offset = float(time_use_arr[0])

        vectors = EDA.visualizer(
            present_traces['trace use'],
            time_use_arr - t_offset,
            param=tl_ts_param,
            delta=delta,
            visualisation_choice=calculate,
            show_plot=False,
            include_mins=driver_settings['include_mins'],
            correct_for_mins_duplication=driver_settings['correct_for_mins_duplication'],
            driver_cutoff_frequency=driver_settings['driver_cutoff_frequency'],
            driver_filter_order=driver_settings['driver_filter_order'],
            filter_driver=driver_settings['filter_driver'],
        )

        # Shift all time-type vectors back to the original time domain
        for _tk in ['time', 'patched time', 'time grid',
                    'relevant peaks times', 'relevant mask times',
                    'interpeak mask times', 'phasic relevant peaks times',
                    'phasic relevant mask times']:
            if _tk in vectors and vectors[_tk] is not None:
                vectors[_tk] = (np.array(vectors[_tk], dtype=float) + t_offset).tolist()

        driver_trad_dict = {
            'driver': {'t': 'time driver', 'signal': 'driver', 'vis_mode': 'lines'},
            'patched driver': {'t': 'patched time driver', 'signal': 'patched driver', 'vis_mode': 'lines'},
            'trace': {'t': 'time', 'signal': 'trace', 'vis_mode': 'lines'},
            'filtered driver': {'t': 'time driver', 'signal': 'filtered driver', 'vis_mode': 'lines'},
            'relevant peaks': {'t': 'relevant peaks times', 'signal': 'relevant peaks heights', 'vis_mode': 'markers'},
            'tonic driver': {'t': 'time driver', 'signal': 'tonic driver', 'vis_mode': 'lines'},
            'phasic driver': {'t': 'time driver', 'signal': 'phasic driver', 'vis_mode': 'lines'},
            'interpolation grid': {'t': 'time grid', 'signal': 'Point to interpolate', 'vis_mode': 'markers'},
            'phasic relevant peaks': {'t': 'phasic relevant peaks times', 'signal': 'phasic relevant peaks heights', 'vis_mode': 'markers'},
            'relevant mask': {'t': 'relevant mask times', 'mask': 'relevant mask', 'signal': 'driver', 'vis_mode': 'markers'},
            'interpeak mask': {'t': 'interpeak mask times', 'mask': 'interpeak mask', 'signal': 'driver', 'vis_mode': 'markers'},
            'phasic relevant mask': {'t': 'phasic relevant mask times', 'mask': 'phasic relevant mask', 'signal': 'phasic driver', 'vis_mode': 'markers'}
        }

        if 'time' in vectors:
            present_drivers.update({'time driver': vectors['time']})   #time è il time use: se ho resamplato, è quello resamplato
        if 'patched time' in vectors:
            present_drivers.update({'patched time driver': vectors['patched time']})

        for obj in ['driver', 'tonic driver', 'phasic driver', 'patched driver']:
            key = driver_trad_dict[obj]['signal']
            if key in vectors:
                present_drivers.update({obj: vectors[key]})
            else:
                present_drivers.update({obj: None})

        if 'filtered driver' in vectors:
            present_drivers.update({'filtered driver': vectors['filtered driver']})
        else:
            present_drivers.update({'filtered driver': None})

        for obj in ['relevant peaks', 'interpolation grid']:
            sig_key = driver_trad_dict[obj]['signal']
            t_key = driver_trad_dict[obj]['t']
            if sig_key in vectors and t_key in vectors:
                present_grid_masks.update({
                    obj: vectors[sig_key],
                    t_key: vectors[t_key]
                })
            else:
                present_grid_masks.update({
                    obj: None,
                    t_key: None
                })

        if 'phasic relevant peaks heights' in vectors and 'phasic relevant peaks times' in vectors:
            present_grid_masks.update({
                'phasic relevant peaks': vectors['phasic relevant peaks heights'],
                'phasic relevant peaks times': vectors['phasic relevant peaks times']
            })
        else:
            present_grid_masks.update({
                'phasic relevant peaks': None,
                'phasic relevant peaks times': None
            })

        for obj in ['relevant mask', 'phasic relevant mask', 'interpeak mask']:
            mask_key = driver_trad_dict[obj]['mask']
            t_key = driver_trad_dict[obj]['t']

            if mask_key in vectors and 'time' in vectors:
                time_arr = np.asarray(vectors['time'])
                mask_arr = np.asarray(vectors[mask_key], dtype=bool)

                present_grid_masks.update({
                    obj: vectors[mask_key],
                    t_key: time_arr[mask_arr].tolist()
                })
            else:
                present_grid_masks.update({
                    obj: None,
                    t_key: None
                })

        if driver_settings['filter_driver'] and ('filtered driver' in vectors):
            present_drivers.update({'use driver': vectors['filtered driver']})
        elif 'driver' in vectors:
            present_drivers.update({'use driver': vectors['driver']})
        else:
            present_drivers.update({'use driver': None})

        # --- calcolo tonic trace e phasic trace (convoluzione con Green) ---
        # Se disponibile una finestra di warm-up (pre-ROI), la convoluzione avviene
        # sull'intera finestra estesa e si estrae solo la porzione ROI.
        # Questo elimina il transitorio da condizioni iniziali nulle.
        params = driver_settings.get('param')
        tonic_drv = present_drivers.get('tonic driver')
        time_drv = present_drivers.get('time driver')

        if params is not None and tonic_drv is not None and time_drv is not None:
            tl, ts = params
            time_analysis = present_traces.get('time analysis') if present_traces else None
            trace_analysis = present_traces.get('trace analysis') if present_traces else None
            warmup_secs = float((present_traces or {}).get('warmup_secs') or 0.0)
            phasic_drv = present_drivers.get('phasic driver')

            if time_analysis is not None and len(time_analysis) > 1 and warmup_secs > 0.0:
                # Calcola driver tonico e fasico sulla finestra estesa (pre-ROI + ROI)
                t_analysis_arr = np.array(time_analysis, dtype=float)
                trace_analysis_arr = np.array(trace_analysis, dtype=float)
                try:
                    t_offset_ext = float(t_analysis_arr[0])
                    vectors_ext = EDA.visualizer(
                        trace_analysis_arr,
                        t_analysis_arr - t_offset_ext,
                        visualisation_choice=['tonic driver', 'phasic driver'],
                        param=tl_ts_param,
                        delta=delta,
                        show_plot=False,
                        include_mins=driver_settings['include_mins'],
                        correct_for_mins_duplication=driver_settings['correct_for_mins_duplication'],
                        driver_cutoff_frequency=driver_settings['driver_cutoff_frequency'],
                        driver_filter_order=driver_settings['driver_filter_order'],
                        filter_driver=driver_settings['filter_driver'],
                    )
                    tonic_drv_ext = np.array(vectors_ext['tonic driver'], dtype=float)
                    phasic_drv_ext = np.array(vectors_ext['phasic driver'], dtype=float)
                    time_drv_ext = np.array(vectors_ext['time'], dtype=float) + t_offset_ext

                    tonic_res_ext = EDA.Tonic_trace(
                        time_drv_ext,
                        tonic_drv_ext,
                        (tl, ts),
                        Green=EDA.Green_EDA,
                        twarm_up=None
                    )

                    dt_ext = float(time_drv_ext[1] - time_drv_ext[0])
                    L_ext = len(time_drv_ext)
                    tau_ext = np.arange(L_ext) * dt_ext
                    g_ext = EDA.Green_EDA(tau_ext, tl, ts)
                    phasic_trace_ext = EDA.convolution(phasic_drv_ext, g_ext, mode='scaled', veca=time_drv_ext, vecb=tau_ext)

                    # Interpola il risultato esteso sulla griglia del driver ROI
                    from scipy.interpolate import interp1d
                    time_drv_arr = np.array(time_drv, dtype=float)
                    tonic_interp = interp1d(np.array(tonic_res_ext['time'], dtype=float),
                                           np.array(tonic_res_ext['tonic trace'], dtype=float),
                                           kind='linear',
                                           bounds_error=False, fill_value='extrapolate')
                    phasic_interp = interp1d(time_drv_ext, phasic_trace_ext, kind='linear',
                                            bounds_error=False, fill_value='extrapolate')
                    present_drivers['tonic trace'] = tonic_interp(time_drv_arr).tolist()
                    present_drivers['phasic trace'] = phasic_interp(time_drv_arr).tolist()

                    # Riga di affidabilità: visibile solo se t_fidelity cade
                    # strettamente dentro la finestra ROI.
                    # Se warmup_secs >= gamma*tl, t_fidelity <= t0_roi → nessuna riga.
                    reliability_t = tonic_res_ext.get('t_fidelity')
                    if (reliability_t is not None
                            and float(time_drv_arr[0]) < float(reliability_t) < float(time_drv_arr[-1])):
                        present_drivers['tonic reliability t'] = float(reliability_t)
                    else:
                        present_drivers['tonic reliability t'] = None

                except Exception:
                    # Fallback: convoluzione standard senza warm-up
                    dt = float(time_drv[1]) - float(time_drv[0])
                    L = len(time_drv)
                    tau = np.arange(L) * dt
                    g = EDA.Green_EDA(tau, tl, ts)
                    time_drv_arr = np.array(time_drv, dtype=float)
                    tonic_res = EDA.Tonic_trace(
                        time_drv_arr,
                        np.array(tonic_drv, dtype=float),
                        (tl, ts),
                        Green=EDA.Green_EDA,
                        twarm_up=None
                    )
                    tonic_trace = np.array(tonic_res['tonic trace'], dtype=float)
                    phasic_trace = EDA.convolution(np.array(phasic_drv), g, mode='scaled', veca=time_drv_arr, vecb=tau)
                    present_drivers.update({'tonic trace': tonic_trace.tolist(), 'phasic trace': phasic_trace.tolist()})
                    reliability_t = tonic_res.get('t_fidelity')
                    if (reliability_t is not None
                            and float(time_drv_arr[0]) < float(reliability_t) < float(time_drv_arr[-1])):
                        present_drivers['tonic reliability t'] = float(reliability_t)
                    else:
                        present_drivers['tonic reliability t'] = None

            else:
                # Nessun warm-up disponibile: convoluzione standard con IC nulle.
                # La traccia tonica è inaffidabile per i primi 5×tau_l secondi.
                dt = float(time_drv[1]) - float(time_drv[0])
                L = len(time_drv)
                tau = np.arange(L) * dt
                g = EDA.Green_EDA(tau, tl, ts)
                time_drv_arr = np.array(time_drv, dtype=float)
                tonic_res = EDA.Tonic_trace(
                    time_drv_arr,
                    np.array(tonic_drv, dtype=float),
                    (tl, ts),
                    Green=EDA.Green_EDA,
                    twarm_up=None
                )
                tonic_trace = np.array(tonic_res['tonic trace'], dtype=float)
                phasic_trace = EDA.convolution(np.array(phasic_drv), g, mode='scaled', veca=time_drv_arr, vecb=tau)
                present_drivers.update({'tonic trace': tonic_trace.tolist(), 'phasic trace': phasic_trace.tolist()})
                reliability_t = tonic_res.get('t_fidelity')
                if (reliability_t is not None
                        and float(time_drv_arr[0]) < float(reliability_t) < float(time_drv_arr[-1])):
                    present_drivers['tonic reliability t'] = float(reliability_t)
                else:
                    present_drivers['tonic reliability t'] = None
        else:
            present_drivers.update({'tonic trace': None, 'phasic trace': None, 'tonic reliability t': None})
        # --- fine calcolo ---

        return present_drivers, present_grid_masks

    return no_update, no_update
            

#Grafici: nella nuova versione divido i grafici per la traccia e quelli per i driver sono separati 

# Grafico per la traccia

@callback(
    Output('combined_plot','figure'),
    Input('present_traces','data'),
    Input('present_drivers','data'),
    Input('trace_vis_choice','data'),
    Input('driver_vis_choice','data'),
    Input('present_grid_masks','data'),
    Input('analyse_data_button','n_clicks'),
    Input('reset_data','n_clicks'),
    State('files_in_folder','value'),
    prevent_initial_call=True
)
def combined_figure(present_traces, present_drivers, trace_vis_choice,
                    driver_vis_choice, present_grid_masks,
                    analyse_n_click, reset_n_click, fname):
    trigger = ctx.triggered_id

    if trigger == 'reset_data':
        return go.Figure()

    def _get_valid_xy(src, time_key, signal_key):
        if src is None:
            return None, None
        x_raw = src.get(time_key)
        y_raw = src.get(signal_key)
        if x_raw is None or y_raw is None:
            return None, None
        x_arr = np.asarray(x_raw, dtype=float)
        y_arr = np.asarray(y_raw, dtype=float)
        if x_arr.ndim != 1 or y_arr.ndim != 1:
            return None, None
        if len(x_arr) == 0 or len(y_arr) == 0 or len(x_arr) != len(y_arr):
            return None, None
        return x_arr.tolist(), y_arr.tolist()

    def _get_valid_mask_xy(src, signal_key, mask_src, mask_key, time_key):
        if src is None or mask_src is None:
            return None, None
        y_raw = src.get(signal_key)
        mask_raw = mask_src.get(mask_key)
        x_raw = mask_src.get(time_key)
        if y_raw is None or mask_raw is None or x_raw is None:
            return None, None
        y_arr = np.asarray(y_raw, dtype=float)
        mask_arr = np.asarray(mask_raw, dtype=bool)
        x_arr = np.asarray(x_raw, dtype=float)
        if y_arr.ndim != 1 or mask_arr.ndim != 1 or x_arr.ndim != 1:
            return None, None
        if len(y_arr) != len(mask_arr) or int(mask_arr.sum()) != len(x_arr):
            return None, None
        return x_arr.tolist(), y_arr[mask_arr].tolist()

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.4, 0.6],
        vertical_spacing=0.05,
        specs=[[{"secondary_y": False}],
               [{"secondary_y": True}]]
    )

    # === PANNELLO SUPERIORE: tracce nel dominio EDA ===
    trace_trad_dict = {
        'trace':          {'store':'traces', 't':'time',          'signal':'trace'},
        'filtered trace': {'store':'traces', 't':'time',          'signal':'filtered trace'},
        'patched trace':  {'store':'traces', 't':'patched time',  'signal':'patched trace'},
        'resampled trace':{'store':'traces', 't':'resampled time','signal':'resampled trace'},
        'tonic trace':    {'store':'drivers','t':'time driver',   'signal':'tonic trace'},
        'phasic trace':   {'store':'drivers','t':'time driver',   'signal':'phasic trace'},
    }
    for vis in (trace_vis_choice or []):
        if vis not in trace_trad_dict:
            continue
        entry = trace_trad_dict[vis]
        src = present_traces if entry['store'] == 'traces' else present_drivers
        x_vals, y_vals = _get_valid_xy(src, entry['t'], entry['signal'])
        if x_vals is None or y_vals is None:
            continue
        fig.add_trace(
            go.Scattergl(x=x_vals, y=y_vals,
                         mode='lines', name=vis),
            row=1, col=1
        )

    # === PANNELLO INFERIORE: driver e componenti ===
    if analyse_n_click is not None and analyse_n_click > 0:
        driver_line_dict = {
            'driver':          {'store': present_drivers, 't': 'time driver',          'signal': 'driver',          'y2': False},
            'patched driver':  {'store': present_drivers, 't': 'patched time driver',  'signal': 'patched driver',  'y2': False},
            'filtered driver': {'store': present_drivers, 't': 'time driver',          'signal': 'filtered driver', 'y2': False},
            'tonic driver':    {'store': present_drivers, 't': 'time driver',          'signal': 'tonic driver',    'y2': False},
            'phasic driver':   {'store': present_drivers, 't': 'time driver',          'signal': 'phasic driver',   'y2': False},
            'trace':           {'store': present_traces,  't': 'time',                 'signal': 'trace',           'y2': True},
            'filtered trace':  {'store': present_traces,  't': 'time',                 'signal': 'filtered trace',  'y2': True},
            'tonic trace':     {'store': present_drivers, 't': 'time driver',          'signal': 'tonic trace',     'y2': True},
            'phasic trace':    {'store': present_drivers, 't': 'time driver',          'signal': 'phasic trace',    'y2': True},
        }
        for vis in (driver_vis_choice or []):
            if vis not in driver_line_dict:
                continue
            entry = driver_line_dict[vis]
            src = entry['store']
            x_vals, y_vals = _get_valid_xy(src, entry['t'], entry['signal'])
            if x_vals is None or y_vals is None:
                continue
            fig.add_trace(
                go.Scattergl(x=x_vals, y=y_vals,
                             mode='lines', name=vis),
                row=2, col=1, secondary_y=entry['y2']
            )

        # Peaks e grid
        peaks_dict = {
            'relevant peaks':       {'t': 'relevant peaks times',        'signal': 'relevant peaks'},
            'interpolation grid':   {'t': 'time grid',                   'signal': 'interpolation grid'},
            'phasic relevant peaks':{'t': 'phasic relevant peaks times',  'signal': 'phasic relevant peaks'},
        }
        for vis in (driver_vis_choice or []):
            if vis in peaks_dict and present_grid_masks is not None and present_grid_masks.get(vis) is not None:
                entry = peaks_dict[vis]
                x_vals, y_vals = _get_valid_xy(present_grid_masks, entry['t'], entry['signal'])
                if x_vals is None or y_vals is None:
                    continue
                fig.add_trace(
                    go.Scattergl(x=x_vals, y=y_vals,
                                 mode='markers', name=vis),
                    row=2, col=1, secondary_y=False
                )

        # Masks
        mask_dict = {
            'relevant mask':       {'t': 'relevant mask times',        'mask': 'relevant mask',        'signal': 'driver'},
            'interpeak mask':      {'t': 'interpeak mask times',       'mask': 'interpeak mask',       'signal': 'driver'},
            'phasic relevant mask':{'t': 'phasic relevant mask times', 'mask': 'phasic relevant mask', 'signal': 'phasic driver'},
        }
        for vis in (driver_vis_choice or []):
            if vis in mask_dict and present_grid_masks is not None and present_grid_masks.get(vis) is not None:
                entry = mask_dict[vis]
                x_vals, y_vals = _get_valid_mask_xy(
                    present_drivers, entry['signal'],
                    present_grid_masks, entry['mask'], entry['t']
                )
                if x_vals is None or y_vals is None:
                    continue
                fig.add_trace(
                    go.Scattergl(x=x_vals, y=y_vals,
                                 mode='markers', name=vis),
                    row=2, col=1, secondary_y=False
                )

    # Marker verticali su entrambi i pannelli
    if present_traces is not None and present_traces.get('markers') and len(present_traces['markers']) > 0:
        for t in present_traces['markers']:
            fig.add_vline(x=t, line_color='red', line_dash='dash')

    # Riga di affidabilità della traccia tonica (pannello superiore)
    reliability_t = (present_drivers or {}).get('tonic reliability t')
    if reliability_t is not None and trace_vis_choice and (
            'tonic trace' in trace_vis_choice or 'phasic trace' in trace_vis_choice):
        fig.add_vline(
            x=float(reliability_t),
            line_dash='dot',
            line_color='orange',
            line_width=1.5,
            annotation_text='tonic reliability',
            annotation_position='top right',
        )

    fig.update_layout(
        title=f'EDA Analysis — {fname}',
        hovermode='x unified'
    )
    fig.update_yaxes(title_text='EDA (µS)', row=1, col=1)
    fig.update_yaxes(title_text='Driver (a.u.)', row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text='EDA (µS)', row=2, col=1, secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text='', row=1, col=1, showticklabels=True)
    fig.update_xaxes(title_text='Time (s)', row=2, col=1)
    return fig


# ROI mode toggle: attiva/disattiva la modalità selezione ROI
@callback(
    Output('roi_mode_active', 'data'),
    Output('roi_mode_toggle', 'style'),
    Input('roi_mode_toggle', 'n_clicks'),
    Input('reset_roi_button', 'n_clicks'),
    Input('reset_data', 'n_clicks'),
    State('roi_mode_active', 'data'),
    prevent_initial_call=True
)
def roi_mode_handler(n_toggle, n_reset, n_reset_data, roi_mode_active):
    trigger = ctx.triggered_id
    if trigger in ['reset_roi_button', 'reset_data']:
        return False, {'display': 'inline-block'}
    active = not (roi_mode_active or False)
    style = {'display': 'inline-block', 'backgroundColor': 'lightgreen' if active else ''}
    return active, style


# ROI: aggiorna roi_store e visibilità pulsanti in base allo zoom/pan sul grafico

@callback(
    Output('roi_store', 'data'),
    Output('apply_roi_button', 'style'),
    Output('reset_roi_button', 'style'),
    Input('combined_plot', 'relayoutData'),
    Input('reset_roi_button', 'n_clicks'),
    Input('open-button-state', 'n_clicks'),
    Input('reset_data', 'n_clicks'),
    State('roi_mode_active', 'data'),
    prevent_initial_call=True
)
def roi_updater(relayout_data, n_reset, n_open, n_reset_data, roi_mode_active):
    trigger = ctx.triggered_id
    hidden = {'display': 'none'}
    visible = {'display': 'inline-block'}

    if trigger in ['reset_roi_button', 'open-button-state', 'reset_data']:
        return {'t0': None, 'tf': None}, hidden, hidden

    if not roi_mode_active:
        return no_update, no_update, no_update

    if relayout_data is None:
        return no_update, no_update, no_update

    if 'xaxis.range[0]' in relayout_data:
        t0 = relayout_data['xaxis.range[0]']
        tf = relayout_data['xaxis.range[1]']
        return {'t0': t0, 'tf': tf}, visible, visible

    if relayout_data.get('xaxis.autorange'):
        return {'t0': None, 'tf': None}, hidden, hidden

    return no_update, no_update, no_update














#Salvataggio dati su txt:

def _crop_available_data_to_roi(available_data, roi_store):
    """Crop all time-indexed arrays in available_data to the active ROI bounds."""
    bounds = _normalize_roi_bounds(roi_store)
    if bounds is None:
        return
    t0_roi, tf_roi = bounds

    # (time_key, [data_keys that share the same time axis])
    groups = [
        ('time',            ['time', 'trace', 'filtered trace']),
        ('patched time',    ['patched time', 'patched trace']),
        ('resampled time',  ['resampled time', 'resampled trace']),
        ('time driver',     ['time driver', 'driver', 'filtered driver', 'tonic driver',
                             'phasic driver', 'patched driver', 'tonic trace', 'phasic trace']),
        ('relevant peaks times',        ['relevant peaks times', 'relevant peaks']),
        ('relevant mask times',         ['relevant mask times', 'relevant mask']),
        ('interpeak mask times',        ['interpeak mask times', 'interpeak mask']),
        ('phasic relevant peaks times', ['phasic relevant peaks times', 'phasic relevant peaks']),
        ('phasic relevant mask times',  ['phasic relevant mask times', 'phasic relevant mask']),
        ('time grid',                   ['time grid', 'interpolation grid']),
    ]

    for t_key, data_keys in groups:
        t_arr_raw = available_data.get(t_key)
        if t_arr_raw is None:
            continue
        t_arr = np.array(t_arr_raw, dtype=float)
        mask = (t_arr >= t0_roi) & (t_arr <= tf_roi)
        for key in data_keys:
            val = available_data.get(key)
            if val is None:
                continue
            arr = np.array(val)
            if arr.ndim == 1 and len(arr) == len(t_arr):
                available_data[key] = arr[mask].tolist()


@callback(
    Output('saving_confirm_message', 'children'),
    Output('delayed-trigger', 'disabled'),
    Output('delayed-trigger', 'n_intervals'),
    Input('save_on_txt_file_button', 'n_clicks'),
    State('saving_settings', 'data'),
    State('trace_settings', 'data'),
    State('present_traces', 'data'),
    State('present_drivers', 'data'),
    State('present_grid_masks', 'data'),
    State('roi_store', 'data'),
    Input('delayed-trigger', 'n_intervals'),
    prevent_initial_call=True
)
def data_saver(n_click, saving_settings, trace_settings, present_traces, present_drivers, present_grid_masks, roi_store, n_int):
    if n_int == 1:
        return '', True, 0

    elif n_int == 0:
        if saving_settings is None:
            return 'saving settings missing', True, 0

        data_to_save_names = saving_settings.get('save_choice', [])
        if data_to_save_names is None or len(data_to_save_names) == 0:
            return 'no data selected to save', True, 0

        logfile = saving_settings.get('log_note', None)
        if logfile is None or logfile == 'insert log notes':
            logfile = None

        save_name = saving_settings.get('file_to_save_name', 'file_name.txt')
        if save_name is None or len(save_name) == 0:
            return 'invalid file name', True, 0

        folderpath = trace_settings.get('work_folder', None)
        if folderpath is None:
            folderpath = os.getcwd()

        save_path = os.path.join(folderpath, save_name)

        # dizionario unico da cui pescare tutti i dati salvabili
        available_data = {}
        if present_drivers is not None:
            available_data.update(present_drivers)
        if present_grid_masks is not None:
            available_data.update(present_grid_masks)
        if present_traces is not None:
            available_data.update(present_traces)    #perchè l'asse dei tempi va protetto

        # Se la ROI è attiva, ritaglia tutti gli array ai suoi bounds
        _crop_available_data_to_roi(available_data, roi_store)


        data_to_save = []
        valid_names = []

        for name in data_to_save_names:
            if name in available_data and available_data[name] is not None:
                data_to_save.append(available_data[name])
                valid_names.append(name)
      

        if len(valid_names) == 0:
            return 'no valid data available to save', True, 0

        EDA.txt_file_writer(
            save_path,
            valid_names,
            *data_to_save,
            delimiter=',',
            auto_ordering=False,
            log_file=logfile
        )

        return 'data saved succesfully', False, 0

    













if __name__ == '__main__':
    app.run(debug=True)
