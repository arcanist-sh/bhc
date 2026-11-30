-- Two constraints of one class in an instance context: a method used at
-- one of their types takes that type's dictionary (directly or through a
-- superclass), not the last one registered.
{-# LANGUAGE ScopedTypeVariables, KindSignatures, MultiParamTypeClasses, FlexibleInstances #-}
module Main where

import Data.Kind (Type)

newtype Tagged (s :: Type -> Type) = Tagged {unTagged :: Int}

data L a = L
data R a = R
data S2 f g a = InL (f a) | InR (g a)

class SumSize f where
  sumSize :: Tagged f

instance (SumSize a, SumSize b) => SumSize (S2 a b) where
  sumSize = Tagged $ unTagged (sumSize :: Tagged a) + unTagged (sumSize :: Tagged b)

instance SumSize L where
  sumSize = Tagged 1

instance SumSize R where
  sumSize = Tagged 1

data Z
class SumSize f => GSum arity f where
  idx :: arity -> Int -> f x -> Int
  leftSize :: arity -> f x -> Int
  leftSize _ _ = 0

instance (GSum arity a, GSum arity b) => GSum arity (S2 a b) where
  idx z i s = case s of
    InL x -> idx z i x
    InR x -> idx z (i + sizeL) x
    where
      sizeL = unTagged (sumSize :: Tagged a)
  leftSize _ _ = unTagged (sumSize :: Tagged a)

instance GSum arity L where
  idx _ i _ = i

instance GSum arity R where
  idx _ i _ = i

main :: IO ()
main = do
  print (leftSize (undefined :: Z) (InL L :: S2 L (S2 R L) ()), leftSize (undefined :: Z) (InL (InL R) :: S2 (S2 R L) L ()))
  print (unTagged (sumSize :: Tagged (S2 L (S2 R L))))
