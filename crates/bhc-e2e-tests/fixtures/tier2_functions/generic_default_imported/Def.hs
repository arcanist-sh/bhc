{-# LANGUAGE DefaultSignatures, FlexibleContexts, TypeOperators #-}
module Def (Def (..)) where
import GHC.Generics

class GDef f where
  gdef :: f p
instance GDef U1 where
  gdef = U1
instance (GDef f, GDef g) => GDef (f :*: g) where
  gdef = gdef :*: gdef
instance GDef f => GDef (f :+: g) where
  gdef = L1 gdef
instance GDef f => GDef (M1 i c f) where
  gdef = M1 gdef
instance Def c => GDef (K1 i c) where
  gdef = K1 def

class Def a where
  def :: a
  default def :: (Generic a, GDef (Rep a)) => a
  def = to gdef

instance Def Int where def = 0
instance Def Bool where def = True
