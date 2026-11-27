-- A generic default (DefaultSignatures) of a class from another module:
-- the instance's default supplies Generic and GDef (Rep Cfg) dictionaries
-- (spec/BHC-BRIEF-0010).
{-# LANGUAGE DeriveGeneric #-}
import Def
import GHC.Generics (Generic)

data Cfg = Cfg { port :: Int, verbose :: Bool } deriving (Show, Generic)
instance Def Cfg

main :: IO ()
main = print (def :: Cfg)
