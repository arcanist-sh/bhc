{-# LANGUAGE DataKinds, TypeFamilies, ScopedTypeVariables, AllowAmbiguousTypes #-}
{-# LANGUAGE TypeApplications, MagicHash, KindSignatures, FlexibleContexts #-}
{-# LANGUAGE UndecidableInstances, UndecidableSuperClasses #-}
-- natVal and natVal' at literals, type families, KnownNat constraints and a
-- KnownNat superclass over an associated type (random's SeedGen).
import Data.Proxy (Proxy (..))
import GHC.Exts (Proxy#, proxy#)
import GHC.TypeLits (KnownNat, Nat, natVal, natVal')

type family Bits a :: Nat
type instance Bits Bool = 16

class KnownNat (Size g) => Gen g where
  type Size g :: Nat
  name :: g -> String

data A = A
data B = B

instance Gen A where
  type Size A = 16
  name _ = "A"

instance Gen B where
  type Size B = Size A
  name _ = "B"

size :: forall g. Gen g => Int
size = fromInteger (natVal' (proxy# :: Proxy# (Size g)))

sizeOf :: forall g. Gen g => g -> Int
sizeOf _ = size @g

twice :: forall n. KnownNat n => Proxy n -> Integer
twice p = 2 * natVal p

newtype Vec (n :: Nat) = Vec [Int]

len :: forall n. KnownNat n => Vec n -> Integer
len _ = natVal (Proxy :: Proxy n)

main :: IO ()
main = do
  print (natVal (Proxy :: Proxy 42))
  print (natVal' (proxy# :: Proxy# 7))
  print (natVal (Proxy @(Bits Bool)) + 1)
  print (size @A, size @B)
  print (sizeOf A + sizeOf B, name A ++ name B)
  print (natVal (Proxy @(Size B)))
  print (twice (Proxy :: Proxy 21))
  print (len (Vec [] :: Vec 5))
