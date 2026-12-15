{-# LANGUAGE ScopedTypeVariables, KindSignatures, MultiParamTypeClasses,
             FlexibleInstances #-}
-- With ScopedTypeVariables an instance head's variables scope over its
-- methods: `Tagged a` below is the head's `a`, though the method's own
-- signature also names a variable `a` (hashable's generic GSum instances).
module Main where

import Data.Kind (Type)

newtype Tagged (s :: Type -> Type) = Tagged {unTagged :: Int}

class SumSize f where
  sumSize :: Tagged f

data Sum f g a = L1 (f a) | R1 (g a)

newtype Leaf a = Leaf a

instance (SumSize f, SumSize g) => SumSize (Sum f g) where
  sumSize = Tagged (unTagged (sumSize :: Tagged f) + unTagged (sumSize :: Tagged g))

instance SumSize Leaf where
  sumSize = Tagged 1

class SumSize f => GSum arity f where
  index :: arity -> Int -> f a -> Int

instance (GSum arity a, GSum arity b) => GSum arity (Sum a b) where
  index t i s = case s of
    L1 x -> index t i x
    R1 x -> index t (i + sizeL) x
    where
      sizeL = unTagged (sumSize :: Tagged a)

instance GSum arity Leaf where
  index _ i _ = i

type Three = Sum Leaf (Sum Leaf Leaf)

main :: IO ()
main = do
  print (index () 0 (L1 (Leaf 'x') :: Three Char))
  print (index () 0 (R1 (L1 (Leaf 'y')) :: Three Char))
  print (index () 0 (R1 (R1 (Leaf 'z')) :: Three Char))
  print (unTagged (sumSize :: Tagged Three))
