# -*- coding: utf-8 -*-
"""
Created on Fri Apr 21 09:36:13 2023

@author: mjulschm
"""
import mesa
import random
from datetime import timedelta,datetime
from config.config import config
import pandas as pd
import numpy as np
import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
import warnings
warnings.simplefilter("ignore", category=FutureWarning)

# def to_datetime(date):
#     timestamp = ((date - np.datetime64('1970-01-01T00:00:00'))
#                  / np.timedelta64(1, 's'))
#     return datetime.utcfromtimestamp(timestamp)

def initialize(self):
    self.profile_id=self.model.grid.load.index[self.model.grid.load.agent_id==self.unique_id][0]
    curve=config.load["Typ"][self.profile_id]
    factor=float(config.load["Faktor"][self.profile_id])
    self.a_power_profile=pd.DataFrame({"time":pd.to_datetime(config.load_profile["time"],format='%d.%m.%Y %H:%M',  errors='coerce'),"power":config.load_profile[curve].astype(float)*factor/self.model.sref})
    self.bid=0
    price=float(config.load["Price"][self.profile_id])
    self.price=price/(100/self.model.sref)
    self.bus=self.model.grid.load.bus[self.profile_id]
    self.profile=self.model.grid.load.profile[self.model.grid.load.agent_id==self.unique_id].values[0]
    self.flex_min=float(config.agent_types["Flexmin"][config.agent_types["Typ"]==self.profile].values[0])
    self.flex_max=float(config.agent_types["Flexmax"][config.agent_types["Typ"]==self.profile].values[0])
    self.cosphi=float(config.agent_types["Cosphi"][config.agent_types["Typ"]==self.profile].values[0])
    self.kvar=float(config.agent_types["kvar-fix"][config.agent_types["Typ"]==self.profile].values[0])/self.model.sref
    
def provide_a_power_range(self):
    try:
        power=self.a_power_profile.loc[self.a_power_profile["time"]==self.model.current_date,"power"]
        if power.empty:
            power=0
        else:
            power=power.values[0]
        a_power_min=self.flex_min*power
        a_power_max=self.flex_max*power
        return [a_power_min, a_power_max]    
    except Exception as e:
        print(self.model.current_date,";", "agent_id:", self.unique_id,";", "Error when reading load_profile", str(e))
        return[0,0]



#----------------------------------------------------------------------------
class res(mesa.Agent):
    "local renewable energy supply agent."
    def __init__(self, model):
        super().__init__(model)
        self.profile_id=self.model.grid.sgen.index[self.model.grid.sgen.agent_id==self.unique_id][0]
        curve=config.res["Input"][self.profile_id]
        factor=float(config.res["Faktor"][self.profile_id])
        self.a_power_profile=pd.DataFrame({"time":pd.to_datetime(config.res_profile["time"],format='%d.%m.%Y %H:%M',  errors='coerce'),"power":config.res_profile[curve].astype(float)*factor/self.model.sref})
        self.ask=0
        price=float(config.res["Price"][self.profile_id])
        self.price=price/(100/self.model.sref)
        self.bus=self.model.grid.sgen.bus[self.profile_id]
        self.profile=self.model.grid.sgen.profile[self.model.grid.sgen.agent_id==self.unique_id].values[0]
        self.flex_min=float(config.agent_types["Flexmin"][config.agent_types["Typ"]==self.profile].values[0])
        self.flex_max=float(config.agent_types["Flexmax"][config.agent_types["Typ"]==self.profile].values[0])
        self.cosphi=float(config.agent_types["Cosphi"][config.agent_types["Typ"]==self.profile].values[0])
        self.kvar=float(config.agent_types["kvar-fix"][config.agent_types["Typ"]==self.profile].values[0])/self.model.sref
        
         
    def utility_function(self, a_power):
        return self.price*a_power*(self.model.timestep.seconds/(60*60))
   
    def bid_function(self, a_power):
        return self.price*a_power*(self.model.timestep.seconds/(60*60))
     
    def step(self):
       power=provide_a_power_range(self)
       min_power=power[0]
       max_power=power[1]
       self.bid=[min_power,max_power,self.bid_function]
       
   
#----------------------------------------------------------------------------        
class ext_grid(mesa.Agent):
   "Ext-Grid-Connection Agent."
   
   def __init__(self, model):
        super().__init__(model)
        self.energy_price=pd.DataFrame({"time":pd.to_datetime(config.spot_price["time"],format='%d.%m.%Y %H:%M',  errors='coerce'),"price":config.spot_price["price (Ct/kWh)"].astype(float)/(100/model.sref)})
        self.energy=config.agents["ext_grid"]["trafo_cap"]/model.sref
        self.bus=model.slack
        self.ask=0
        self.bid=0
        self.margin=config.agents["ext_grid"]["margin"]/(100/model.sref)
        self.cosphi=np.nan
        self.kvar=np.nan
        
   def ask_function(self, a_power):
       price=self.price
       return (price-self.margin)*a_power*(self.model.timestep.seconds/(60*60))
   
   def bid_function(self, a_power):
        price=self.price
        return (price+self.margin)*a_power*(self.model.timestep.seconds/(60*60))
  #two different bid functions, so that ext_grid agent buys energy at lower prices and sells at higher prices as the external energy price
  
   def step(self):
       price=self.energy_price.loc[self.energy_price["time"]==self.model.current_date,"price"]
       if price.empty:
            self.ask=[0,0,0]
       else:
            self.price=price.values[0]
            self.ask=[0,self.energy,self.ask_function]
            self.bid=[0,self.energy,self.bid_function]
       
       
       
#----------------------------------------------------------------------------
class household(mesa.Agent):
   "Household-Agent."
   def __init__(self, model):
        super().__init__(model)
        initialize(self)
   
   def utility_function(self, a_power):
       return self.price*a_power

   def bid_function(self, a_power):
       return self.price*a_power*(self.model.timestep.seconds/(60*60))
   
   def step(self):
       power=provide_a_power_range(self)
       min_power=power[0]
       max_power=power[1]
       self.ask=[min_power,max_power,self.bid_function]
       
#----------------------------------------------------------------------------       
class industry(mesa.Agent):
   "Industrial-Agent."
   def __init__(self, model):
        super().__init__(model)
        initialize(self)

   
   def utility_function(self, a_power):
        return self.price*a_power*(self.model.timestep.seconds/(60*60))

   def bid_function(self, a_power):
       a=self.utility_function(a_power)
       return self.utility_function(a_power)
    
   def step(self):
       power=provide_a_power_range(self)
       min_power=power[0]
       max_power=power[1]
       self.ask=[min_power,max_power,self.bid_function]
     
       
#----------------------------------------------------------------------------       

class heatpump(mesa.Agent):
    def __init__(self, model):
        super().__init__(model)
        self.R=7 # in [K/kW]
        self.C=45 #in [Wh/(m^2*K)]
        self.area=100
        self.C_adapted=self.C*self.area/1000 #100m^2, 1000W/kW; -> Einheit von C in kWh/K)
        self.cop=3.5
        self.T_set=20
        self.T_in=18
        self.T_min=18
        self.T_max=24
        self.F=0.95 #ein Faktor für weniger geheizte Räume
        self.P_max_cap=12
        self.Q_dot_max= self.P_max_cap*self.cop
        self.price=10/(100/self.model.sref)
        self.bid=0
        self.ask=0
        self.profile_id=self.model.grid.load.index[self.model.grid.load.agent_id==self.unique_id][0]
        self.bus=self.model.grid.load.bus[self.profile_id]
        self.profile=self.model.grid.load.profile[self.model.grid.load.agent_id==self.unique_id].values[0]
        self.cosphi=float(config.agent_types["Cosphi"][config.agent_types["Typ"]==self.profile].values[0])
        self.kvar=float(config.agent_types["kvar-fix"][config.agent_types["Typ"]==self.profile].values[0])/self.model.sref
        self.soc=0.5

   
    def update_status(self):
            if len(self.model.results)!=0:
                try:
                    result=self.model.results[int(self.model.stepcount-1)]["agents"]
                except Exception:
                    result={}
                if isinstance(result, pd.DataFrame):
                    result=result[result["Agent ID"]==self.unique_id]   
                    energy=np.abs(result["Energy bought [kWh]"]).values[0]
            else:
                energy=0
                
            T_amb = float(self.model.temperature_df[self.model.temperature_df.loc[:,"time"]==self.model.current_date].values[0][1])
            Q_dot=np.abs(energy/self.model.timestep.seconds*(60*60)*self.cop)
            T_in=self.T_in
            i=0
            while i<self.model.timestep.total_seconds()/60: #in Minuten-Schritten
                        dT_indt=((1/(self.R*self.C_adapted)*(T_amb-T_in)+1/self.C_adapted*Q_dot))/60 #gibt Temperaturunterschied pro Minute             
                        T_in+=dT_indt
                        i=i+1
            self.T_in=T_in
            self.soc=(self.T_in-self.T_min)/(self.T_max-self.T_min)


    def forecast_min(self):
            T_amb = float(self.model.temperature_df[self.model.temperature_df.loc[:,"time"]==self.model.current_date+self.model.timestep].values[0][1])
            T_in=self.T_in
            i=1
            Q_sum=0
            while T_in>=self.T_min: #Loop solange keine Heizung ntwendig ist
                        dT_indt=(1/(self.R*self.C_adapted)*(T_amb-T_in))/60 #gibt Temperaturunterschied pro Minute             
                        T_in=T_in+dT_indt
                        if i==15:
                            Q_dot=0
                            break
                        i=i+1
            while i<15:
                Q_dot=max(min((self.T_min-T_in)*self.C_adapted*60-1/self.R*(T_amb-T_in), self.Q_dot_max),0) #Heizleistung pro Minute
                dT_indt=((1/(self.R*self.C_adapted)*(T_amb-T_in)+1/self.C_adapted*Q_dot))/60 #gibt Temperaturunterschied pro Minute             
                T_in+=dT_indt
                Q_sum+=Q_dot/60 #Gesamt-Wärmeenergiemenge
                i=i+1
            P_min=Q_sum/self.cop*(60*60)/self.model.timestep.seconds
            return(P_min)
    
    
    def forecast_max(self):
            T_amb = float(self.model.temperature_df[self.model.temperature_df.loc[:,"time"]==self.model.current_date+self.model.timestep].values[0][1])
            T_in=self.T_in
            i=1
            Q_sum=0
            while T_in<=self.T_max: #Loop solange Heizung möglich ist:
                        Q_dot=self.Q_dot_max #Heizleistung pro Minute
                        dT_indt=((1/(self.R*self.C_adapted)*(T_amb-T_in)+1/self.C_adapted*Q_dot))/60
                        T_in=T_in+dT_indt
                        Q_sum+=Q_dot/60
                        if T_in>=self.T_max:
                            break
                        if i==15:
                            break
                        i=i+1
            while i<15:
                Q_dot=max(min((self.T_max-T_amb)*1/self.R, self.Q_dot_max),0) #Heizleistung, so dass T_max gehalten wird
                Q_sum+=Q_dot/60 #Gesamt-Wärmeenergiemenge
                i=i+1
            P_max=Q_sum/self.cop*(60*60)/self.model.timestep.seconds
            return(P_max)
    
    def ask_function(self, a_power):
            if self.T_in>=self.T_set:
                return self.price/1.5*a_power*(self.model.timestep.seconds/(60*60)) 
            elif self.T_in>=self.T_set-1:
                return self.price*a_power*(self.model.timestep.seconds/(60*60))
            elif self.T_in>=self.T_set-2:
                return self.price*a_power*1.5*(self.model.timestep.seconds/(60*60))
            else:
                return self.price*a_power*2*(self.model.timestep.seconds/(60*60))  
        
    def step(self):
            self.update_status()
            p_min=self.forecast_min()
            p_max=self.forecast_max()
            self.ask=[p_min/self.model.sref, p_max/self.model.sref, self.ask_function] 
            self.bid=0



# class heatpump(mesa.Agent):
#    "Heatpump-Agent."
#    def __init__(self,  model):
#         super().__init__( model)
#         initialize(self)
   
#    def utility_function(self, a_power):
#        return self.price*a_power

#    def bid_function(self, a_power):
#        return self.price*a_power*(self.model.timestep.seconds/(60*60))  
 
#    def step(self):
#        power=provide_a_power_range(self)
#        min_power=power[0]
#        max_power=power[1]
#        self.ask=[min_power,max_power,self.bid_function]
#----------------------------------------------------------------------------
class farm(mesa.Agent):
    "Farm-Agent."
    def __init__(self, model):
        super().__init__(model)
        initialize(self)
 
    def utility_function(self, a_power):
         return self.price*a_power

    def bid_function(self, a_power):
        a=self.price*a_power*(self.model.timestep.seconds/(60*60))
        return a
 
    def step(self):
       power=provide_a_power_range(self)
       min_power=power[0]
       max_power=power[1]*1000
       self.ask=[min_power,max_power,self.bid_function]
       
 #----------------------------------------------------------------------------
class charging_station(mesa.Agent):
     "Charging-Station_Agent."
     def __init__(self, model):
         super().__init__( model)
         initialize(self)
     
     def utility_function(self, a_power):
          return self.price*a_power*(self.model.timestep.seconds/(60*60))

     def bid_function(self, a_power):
         a=self.price*a_power*(self.model.timestep.seconds/(60*60))
         return a
   
      
     def step(self):
       power=provide_a_power_range(self)
       min_power=power[0]
       max_power=power[1]
       self.ask=[min_power,max_power,self.bid_function]
        
#----------------------------------------------------------------------------
class storage(mesa.Agent):
      "Storage_Agent."
      def __init__(self, model):
          super().__init__(model)
          profile_id=model.grid.storage.index[model.grid.storage.agent_id==self.unique_id][0]
          self.capacity=config.storage["Capacity"]
          self.discharge=config.storage["discharge_15min"]
          self.efficiency=config.storage["efficiency"]
          self.max_power=config.storage["Power"]
          self.bus=model.grid.storage.bus[profile_id]
          self.price=3/(100/self.model.sref)
          self.margin=2/(100/self.model.sref)
          self.soc=config.storage["SOC_start"]
          self.capital=0
          self.cosphi=1
          self.kvar=np.nan

      def provide_a_power(self,result):
          if len(result)!=0:
             if result["Energy total [kWh]"].to_numpy()[0]>=0:
                 energy=result["Energy total [kWh]"].to_numpy()[0]/self.efficiency
             else:
                 energy=result["Energy total [kWh]"].to_numpy()[0]*self.efficiency
             self.soc=min(max((self.soc*self.discharge)-energy/self.capacity,0),1)
          a_power_discharge=min(self.soc*self.capacity*60*60/self.model.timestep.seconds, self.max_power)/self.model.sref*self.efficiency
          a_power_charge=min((1-self.soc)*self.capacity*60*60/self.model.timestep.seconds, self.max_power)/self.model.sref/self.efficiency
          return [a_power_discharge, a_power_charge]    
            
      def ask_function(self, x):
              return (self.price-self.margin)*x*(self.model.timestep.seconds/(60*60))*(100/self.model.sref)

      def bid_function(self, x):
              return (self.price+self.margin)*x*(self.model.timestep.seconds/(60*60))*(100/self.model.sref)
        
      def offer_function(self, x):
        return 8*x*(self.model.timestep.seconds/(60*60))*(100/self.model.sref)
      
      def step(self):
          try:
              result={}
              if len(self.model.results)!=0:
                  result=self.model.results[int(self.model.stepcount-1)]["agents"]
                  if isinstance(result, pd.DataFrame):
                      result=result[result["Agent ID"]==self.unique_id]   
                      self.capital+=result["Revenue [€]"].to_numpy()[0]
              power=self.provide_a_power(result)
              max_power_discharge=power[0]
              max_power_charge=power[1]         
              self.ask=[0,max_power_charge,self.ask_function]
              self.bid=[0,max_power_discharge, self.bid_function]
             
              self.ask_function(1)
              self.bid_function(1)
          except Exception:
                logger.error(f"Bidding error for agent {self.unique_id}; Date: {self.model.current_date}")
                self.ask=[0,0,self.offer_function]
                self.bid=[0,0,self.offer_function]
#-------------------------------------------------------------------------------------------
class EV(mesa.Agent):

    def __init__(self,  model, car_type, base_node, work_node, loading_power, profile):
        super().__init__(model)
        self.car_type = car_type
        self.base_node = base_node
        self.work_node = work_node
        self.home_base_loading_power = 0
        self.work_loading_power = loading_power
        self.profile = profile	
        self.cosphi_ini= float(config.cars["Cosphi"][config.cars["type"]==self.car_type].values[0]) #only, if connected to node within LEC 
        self.kvar_ini = float(config.cars["kvar-fix"][config.cars["type"]==self.car_type].values[0])/self.model.sref  #only, if connected to node within LEC 
        self.cosphi=np.nan
        self.kvar=np.nan
        self.consumption_1km = 0
        self.max_capacity = 0
        self.SOC = 0
        self.SOC_rel = 0
        self.min_loading_power = 0
        #self.mean_loading_power = 0
        self.max_loading_power = 0
        self.temp_coef_charge = 0
        self.temp_coef_driving = 0
        self.base_price = 0
        self.current_loading_power = 0
        self.bid=0
        self.ask=0
        self.utility=0
        self.forecast_steps=config.agents["ev"]["forecast_steps"]
        self.utility_df=config.cars.loc[config.cars["type"]==car_type,:]
        self.profile_df=[]
        self.capital_inside_LEC=0
        self.capital_outside_LEC=0
        self.energy_inside_LEC=0
        self.energy_outside_LEC=0
        self.utility_ext=0
        """
        car_status:
        1: loading
        2: nothing
        3: driving
        4: at work
        """
        self.status = 2
        self.current_km = 0
        self.load_parameter()
        self.ask_ext=0
        columns = ['car_type', 'soc', 'status', 'km', 'loading_power']
        self.results_df = pd.DataFrame(columns=columns)

    def load_parameter(self):
        self.max_capacity = float(config.cars.loc[config.cars["type"] == self.car_type]["capacity"].reset_index(drop=True)[0])
        self.SOC = self.max_capacity * 0.35
        self.SOC_rel = self.SOC/self.max_capacity
        self.consumption_1km = float(config.cars.loc[config.cars["type"] == self.car_type]["consumption_1km"].reset_index(drop=True)[0])
        self.home_base_loading_power = self.model.grid.bus.loc[self.base_node, 'ev_charger_p_max']
        try:
            self.profile_df_2021 = config.profiles2021.loc[config.profiles2021.index == self.profile].reset_index(drop=True)
        except Exception:
            print()
        try:
            self.profile_df_2022 = config.profiles2022.loc[config.profiles2022.index  == self.profile].reset_index(drop=True)
            
        except Exception:
            print()
        try:
             self.profile_df_2023 = config.profiles2023.loc[config.profiles2023.index  == self.profile].reset_index(drop=True)    
        except Exception:
             print()
        
    
    def get_profile_df(self):
        if self.model.current_date.year==2021:
            profile_df =self.profile_df_2021
        if self.model.current_date.year==2022:
            profile_df = self.profile_df_2022
        if self.model.current_date.year==2023:
            profile_df = self.profile_df_2023
        return(profile_df)
    
    def temperature_efficiency_driving(self, temp_c):
        if temp_c < 0:
            self.temp_coef_driving = 1.3
        elif temp_c > 35:
            self.temp_coef_driving = 1.1
        else:
            self.temp_coef_driving = 1.0

    def temperature_efficiency_charging(self, temp_c):
        if temp_c < 0:
            self.temp_coef_charge = 0.5
        elif temp_c < 15:
            self.temp_coef_charge = 0.7
        elif temp_c > 35:
            self.temp_coef_charge = 0.8
        else:
            self.temp_coef_charge = 1.0

    def car_status(self):
        if self.model.current_date.year !=  (self.model.current_date - timedelta(minutes=15)).year:
            self.profile_df=self.get_profile_df()
        if len(self.profile_df)==0:
               self.profile_df=self.get_profile_df()
        self.status = self.profile_df[str(self.model.current_date)].values[0]
        self.current_km = self.profile_df[str(self.model.current_date)].values[1]
        self.temperature_efficiency_driving(self.model.temperature)
        self.temperature_efficiency_charging(self.model.temperature)

        if self.status == 1:
            self.max_loading_power = self.home_base_loading_power
            self.cosphi=self.cosphi_ini
            self.kvar=self.kvar_ini
            self.bus=self.base_node
        
        if self.status == 2:
            self.max_loading_power = 0
            self.cosphi=np.nan
            self.kvar=np.nan
            self.bus=np.nan
       
        if self.status == 3:
            self.max_loading_power = 0
            self.cosphi=np.nan
            self.kvar=np.nan
            self.bus=np.nan

        if self.status == 4:
            self.bus=self.work_node
            self.max_loading_power = self.work_loading_power
            if np.isnan(self.work_node):
                self.cosphi=np.nan
                self.kvar=np.nan
                
            else:
                self.cosphi=self.cosphi_ini
                self.kvar=self.kvar_ini
                
                    


    
    def charging(self, loading_power):
        if self.SOC_rel < 0.8:
            #Ladevorgang wenn SOC unterhalb 80% bleibt
            if (0.8 * self.max_capacity - self.SOC) >= (loading_power * (self.model.timestep.seconds/(60*60)) * self.temp_coef_charge):
                self.current_loading_power = (loading_power * self.temp_coef_charge)
                self.SOC = self.SOC + self.current_loading_power * (self.model.timestep.seconds/(60*60))
                self.SOC_rel = self.SOC / self.max_capacity
            #Ladevorgang wenn 80% überschritten werden
            else:
                #Ladevorgang bis 80% 
                rest_loading_energy = loading_power*(self.model.timestep.seconds/(60*60))-((0.8 * self.max_capacity - self.SOC)/(self.temp_coef_charge))
                self.SOC = 0.8 * self.max_capacity
                self.SOC_rel = self.SOC / self.max_capacity
                #Ladevorgang ab 80% 
                if (self.max_capacity - self.SOC) >= (rest_loading_energy * self.temp_coef_charge):
                    rest_loading_Power = rest_loading_energy * self.temp_coef_charge /(self.model.timestep.seconds/(60*60))
                    self.SOC = self.SOC + rest_loading_Power * (self.model.timestep.seconds/(60*60))
                    self.SOC_rel = self.SOC / self.max_capacity
                    self.current_loading_power = loading_power
                else:
                    rest_loading_Power = ((self.max_capacity - self.SOC) * self.temp_coef_charge)/(self.model.timestep.seconds/(60*60))
                    self.SOC = self.max_capacity
                    self.SOC_rel = self.SOC / self.max_capacity
                    self.current_loading_power = rest_loading_Power
        else:
            if (self.max_capacity - self.SOC) >= (loading_power * (self.model.timestep.seconds/(60*60)) * self.temp_coef_charge * (1 - (self.SOC_rel - 0.8) / 0.2)):
                self.current_loading_power = loading_power * self.temp_coef_charge * (1 - (self.SOC_rel - 0.8) / 0.2)
                self.SOC = self.SOC + self.current_loading_power * (self.model.timestep.seconds/(60*60))
                self.SOC_rel = self.SOC / self.max_capacity
            else:
                self.current_loading_power = ((self.max_capacity - self.SOC) * self.temp_coef_charge)
                self.SOC = self.max_capacity
                self.SOC_rel = self.SOC / self.max_capacity

    def calculate_utility(self):
        if self.min_loading_power != 0:
            price=1.5  
        else:
            lp=min(self.max_loading_power,self.utility_df["max_lp"].values[0])
    
            price = (float(self.utility_df["base_price"].values[0]) + (float(self.utility_df["price_max_soc"].values[0]) - (float(self.utility_df["price_max_soc"].values[0])-float(self.utility_df["price_min_soc"].values[0]))*self.SOC_rel) +
                         float(self.utility_df["price_min_lp"].values[0]) +( float(self.utility_df["price_max_lp"].values[0]) - float(self.utility_df["price_min_lp"].values[0] ))*lp/float(self.utility_df["max_lp"].values[0]))

        return price


    def driving(self):
        return self.consumption_1km * self.current_km * self.temp_coef_driving

    def state_of_charge(self):
        result={}
        power=0
        
        if len(self.model.results)!=0:
            try:
                result=self.model.results[int(self.model.stepcount-1)]["agents"]
            except Exception:
                result={}
            if isinstance(result, pd.DataFrame):
                result=result[result["Agent ID"]==self.unique_id]   
                energy=np.abs(result["Energy bought [kWh]"]).values[0]
                self.capital_inside_LEC+=result["Revenue [€]"].values[0]
                self.energy_inside_LEC+=energy
                
        if self.ask_ext!=0:
            price=self.model.agents[self.model.grid.ext_grid["agent_id"].values[0]-1].energy_price
            price=price[price["time"]==(self.model.current_date-self.model.timestep)]["price"].values[0]
            if self.ask_ext[2](1)>=price:
                energy=np.abs(self.ask_ext[1]*self.model.sref*self.model.timestep.seconds/(60*60))
                revenue=price/100*energy
                self.capital_outside_LEC+=revenue
                self.energy_outside_LEC+=energy
                self.utility_ext+=self.ask_ext[2](energy)/100
                
                
        if self.status == 1:
            self.charging(energy*4)
            self.SOC_rel = self.SOC/self.max_capacity

        if self.status == 2:
            self.current_loading_power = 0

        if self.status == 3:
            self.SOC = self.SOC - self.driving()
            self.SOC_rel = self.SOC / self.max_capacity
            self.current_loading_power = 0

        if self.status == 4:
            self.charging(energy*4)
            self.SOC_rel = self.SOC/self.max_capacity

    
    def forecast_min(self, i):
        counter_load = 0
        energy_consumption = 0
        energy_loading = []

        start_step = self.model.current_date

        if isinstance(start_step, pd.Timestamp) or isinstance(start_step, datetime):
            start_step = start_step.strftime("%Y-%m-%d %H:%M:%S")

        data_series =  self.profile_df.iloc[0, :]

        if start_step not in data_series.index:
            raise ValueError("Der Startschritt ist nicht im DataFrame enthalten.")

        start_index = data_series.index.get_loc(start_step)
        end_index = min(start_index + i, len(data_series))
        counter=0
        for n in range(start_index, end_index):
            if data_series.iloc[n]==3:
                if data_series.iloc[n+1] in (1,4):
                    counter+=1
            if counter==2:
                break
        n=min(i,n, len(data_series))
        expected_soc=pd.DataFrame(index=range(n-1),columns=["SOC"])
        expected_soc.loc[n,"SOC"]=self.max_capacity*0.1
        step=n
        for outer_step in range(start_index, n+start_index):
                try:
                    current_value = data_series.iloc[ n+2*start_index-outer_step]
                except:
                    print()
                time=self.model.current_date+self.model.timestep*(n+start_index-outer_step)                
            
                if current_value == 1:   
                    #self.temperature_efficiency_charging(self.model.temperature)
                    energy_loading=self.home_base_loading_power*0.7*self.model.timestep.seconds/(60*60)
                    expected_soc.loc[step-1,"SOC"]=max(expected_soc.loc[step,"SOC"]-energy_loading,0)

                elif current_value == 2:
                    expected_soc.loc[step-1,"SOC"]=expected_soc.loc[step,"SOC"]
    
                elif current_value == 3:
                    km = self.profile_df[str(time)].values[1]
                    #self.temperature_efficiency_driving(self.model.temperature)
                    energy_consumption = self.consumption_1km * km * 1.35
                    expected_soc.loc[step-1,"SOC"]=expected_soc.loc[step,"SOC"]+energy_consumption 
                    
                elif current_value == 4:
                    #self.temperature_efficiency_charging(self.model.temperature)
                    energy_loading=(self.work_loading_power * 0.7 * self.model.timestep.seconds/(60*60))
                    expected_soc.loc[step-1,"SOC"]=max(expected_soc.loc[step,"SOC"]-energy_loading,0)
                if  expected_soc.loc[step-1,"SOC"] is np.nan:
                    print("")
                step-=1 
            # if counter_load>0 and (energy_consumption *1.1- expected_soc) > 0:
            #     if counter_load > 1:
            #         i = 1
            #         energy = 0
            #         while i < counter_load:
            #             energy = energy + energy_loading[i]
            #             i += 1
    
            #         if energy < (energy_consumption*1.1-expected_soc):
            #             min_loading_power.append(max((energy_consumption*1.1 -expected_soc- energy)/(self.model.timestep.seconds/(60*60)),0))
            #         else:
            #             min_loading_power.append(0)
            #     else:
            #         min_loading_power.append( max((energy_consumption*1.1-expected_soc)/(self.model.timestep.seconds/(60*60)),0))
            # else:
            #     min_loading_power.append(0)
            # expected_soc=expected_soc-energy_consumption+min_loading_power[outer_step]*self.model.timestep.seconds/(60*60)* self.temp_coef_charge
  
        self.min_loading_power= max((expected_soc.loc[0,"SOC"]-self.SOC)/0.7/self.model.timestep.seconds*(60*60),0)


    def forecast_max(self):
         if self.status == 1:   
             self.max_loading_power = self.home_base_loading_power
         elif self.status == 4:   
             self.max_loading_power = self.work_loading_power
         else:
              self.max_loading_power = 0  
              
         if (self.max_capacity - self.SOC) < (self.max_loading_power * self.temp_coef_charge)*(self.model.timestep.seconds/(60*60)):
                 self.max_loading_power= ((self.max_capacity - self.SOC) * self.temp_coef_charge)/(self.model.timestep.seconds/(60*60))
        
            
             


    def results(self):
        if self.model.stepcount < 1000:
            new_row = {'car_type': self.car_type, 'soc': self.SOC,'soc_rel': self.SOC_rel * 100, 'status': self.status, 'km': self.current_km,
                       'min_loading_power': self.min_loading_power , 'max_loading_power': self.max_loading_power}
            self.results_df = self.results_df._append(new_row, ignore_index=True)

        if self.model.stepcount == 1000:
            new_row = {'car_type': self.car_type, 'soc': self.SOC,'soc_rel': self.SOC_rel * 100, 'status': self.status, 'km': self.current_km,
                       'min_loading_power': self.min_loading_power , 'max_loading_power': self.max_loading_power}
            self.results_df = self.results_df._append(new_row, ignore_index=True)
            dataname = f"{self.ID}_export.xlsx"
            self.results_df.to_excel(dataname, index=False)

    def ask_function(self, x):
         return (self.price)*x*(self.model.timestep.seconds/(60*60))



    def step(self):
        self.state_of_charge()
        self.car_status()
        self.ask_ext=0
        self.ask=0
        #self.results()
        if self.status in [1,4]:
            self.forecast_min(self.forecast_steps)
            self.forecast_max() 
            self.utility=self.calculate_utility()
            if self.min_loading_power>=self.max_loading_power:
                self.min_loading_power=self.max_loading_power
            if not np.isnan(self.bus):
                self.price=self.utility/(1/self.model.sref)
                self.ask=[self.min_loading_power/self.model.sref, self.max_loading_power/self.model.sref, self.ask_function]           
            if np.isnan(self.bus):
                self.price=self.utility/(1/self.model.sref)
                self.ask_ext=[self.min_loading_power/self.model.sref, self.max_loading_power/self.model.sref, self.ask_function] 

    
    
    #def mean_loading(self, i):
    #     counter_1 = 0
    #     counter_3 = 0
    #     counter_4 = 0
    #     energy_consumption = 0
    #     indices_1 = []
    #     indices_3 = []
    #     indices_4 = []

    #     start_step = self.current_date_str
    #     df = self.profile_df

    #     if isinstance(start_step, pd.Timestamp) or isinstance(start_step, datetime.datetime):
    #         start_step = start_step.strftime("%Y-%m-%d %H:%M:%S")

    #     data_series = df.iloc[0, 1:]

    #     if start_step not in data_series.index:
    #         raise ValueError("Der Startschritt ist nicht im DataFrame enthalten.")

    #     start_index = data_series.index.get_loc(start_step)
    #     end_index = min(start_index + i, len(data_series))

    #     for step in range(start_index, end_index):
    #         current_value = data_series.iloc[step]  # Wert aus der ersten Zeile
    #         current_index = data_series.index[step]

    #         # Wenn der Wert eine "1" ist
    #         if current_value == 1:
    #             counter_1 += 1
    #             indices_1.append(current_index)  # Bereits String

    #         # Wenn der Wert eine "3" ist
    #         elif current_value == 3:
    #             counter_3 += 1
    #             indices_3.append(current_index)
    #             km = self.profile_df[str(step*self.delta_t+self.date_object)][1]
    #             temperature = self.profile_df[str(step*self.delta_t+self.date_object)][2]
    #             self.temperature_efficiency_driving(temperature)
    #             energy_consumption = energy_consumption + self.consumption_1km * km * self.temp_coef_driving *2

    #             # Abbruchbedingung: Wenn das nächste Element eine 1, 2 oder 4 ist, Schleife abbrechen
    #             if step + 1 < len(data_series) and data_series.iloc[step + 1] in [1, 2, 4]:
    #                 break

    #         # Wenn der Wert eine "4" ist (ähnlich wie "1")
    #         elif current_value == 4:
    #             counter_4 += 1
    #             indices_4.append(current_index)

    #         # Wenn der Wert eine "2" ist, wird nichts getan, einfach weitermachen
    #         elif current_value == 2:
    #             continue
    #     if (counter_1+counter_4) and (energy_consumption-self.SOC)> 0:
    #         self.mean_loading_power = (energy_consumption - self.SOC) / ((counter_1 + counter_4) * 0.25)
    #     else:
    #         self.mean_loading_power = 0
