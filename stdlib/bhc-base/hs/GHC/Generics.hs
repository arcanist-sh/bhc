{-# LANGUAGE TypeOperators, KindSignatures, TypeFamilies, MagicHash #-}
-- |
-- Module      : GHC.Generics
-- Description : Datatype-generic representations
-- License     : BSD-3-Clause
--
-- base's @GHC.Generics@ (spec/BHC-BRIEF-0010): the representation types,
-- 'Generic' and 'Generic1' with their 'Rep' / 'Rep1', and the metadata
-- classes.
--
-- = Differences from base
--
-- * Metadata is not type-level: @deriving Generic@ names each datatype,
--   constructor and field by a type of its own, and 'Datatype',
--   'Constructor' and 'Selector' answer for it. Code that reads metadata
--   through these classes works unchanged; code that matches @'MetaData …@
--   at the type level does not.
-- * The representation types are monomorphic in their kind (@Type -> Type@
--   where base is poly-kinded).
-- * 'M1', 'K1' and the other wrappers are data types (the derived @from@
--   and @to@ build them as such), not newtypes.
-- * 'URec' is a type family whose instances are the data types 'UAddr',
--   'UChar', 'UDouble', 'UFloat', 'UInt' and 'UWord' (in base, a data
--   family with those instances). Their fields hold boxed values, as bhc
--   approximates @Char#@ by 'Char' and @Addr#@ by @Ptr ()@.
module GHC.Generics
  ( -- * Representation types
    V1
  , U1 (..)
  , Par1 (..)
  , Rec1 (..)
  , K1 (..)
  , M1 (..)
  , (:+:) (..)
  , (:*:) (..)
  , (:.:) (..)
    -- * Unboxed fields
  , URec
  , UAddr (..)
  , UChar (..)
  , UDouble (..)
  , UFloat (..)
  , UInt (..)
  , UWord (..)
    -- * Synonyms
  , Rec0
  , D1
  , C1
  , S1
    -- * Tags
  , R
  , D
  , C
  , S
    -- * Metadata
  , Datatype (..)
  , Constructor (..)
  , Selector (..)
  , Fixity (..)
  , FixityI
  , Associativity (..)
  , prec
  , SourceUnpackedness (..)
  , SourceStrictness (..)
  , DecidedStrictness (..)
  , Meta
    -- * Generic type classes
  , Generic (..)
  , Generic1 (..)
  ) where

import Data.Kind (Type)
import Foreign.Ptr (Ptr)

infixr 5 :+:
infixr 6 :*:
infixr 7 :.:

-- | Void: a type with no constructors.
data V1 (p :: Type)

-- | Unit: a constructor without arguments.
data U1 (p :: Type) = U1
  deriving (Eq, Ord, Show)

-- | The parameter (in 'Rep1').
newtype Par1 p = Par1 { unPar1 :: p }
  deriving (Eq, Ord, Show)

-- | A recursive occurrence of the parameter's functor (in 'Rep1').
newtype Rec1 f (p :: Type) = Rec1 { unRec1 :: f p }

-- | A constant: a field of type @c@.
newtype K1 i c (p :: Type) = K1 { unK1 :: c }
  deriving (Eq, Ord, Show)

-- | Metadata: a datatype, constructor or field, described by @c@.
newtype M1 i c f (p :: Type) = M1 { unM1 :: f p }

-- | Sums: a choice between constructors.
data (:+:) f g (p :: Type) = L1 (f p) | R1 (g p)

-- | Products: a constructor's fields.
data (:*:) f g (p :: Type) = f p :*: g p

-- | Composition (in 'Rep1').
newtype (:.:) f g (p :: Type) = Comp1 { unComp1 :: f (g p) }

-- | A field of an unboxed type (in a generic representation of a type with
-- one): @URec Char@ is 'UChar', and so on.
type family URec (a :: Type) :: Type -> Type

type instance URec (Ptr ()) = UAddr
type instance URec Char = UChar
type instance URec Double = UDouble
type instance URec Float = UFloat
type instance URec Int = UInt
type instance URec Word = UWord

-- | A field of type @Addr#@.
data UAddr (p :: Type) = UAddr { uAddr# :: Addr# }
  deriving (Eq, Ord)

-- | A field of type @Char#@.
data UChar (p :: Type) = UChar { uChar# :: Char# }
  deriving (Eq, Ord, Show)

-- | A field of type @Double#@.
data UDouble (p :: Type) = UDouble { uDouble# :: Double# }
  deriving (Eq, Ord, Show)

-- | A field of type @Float#@.
data UFloat (p :: Type) = UFloat { uFloat# :: Float# }
  deriving (Eq, Ord, Show)

-- | A field of type @Int#@.
data UInt (p :: Type) = UInt { uInt# :: Int# }
  deriving (Eq, Ord, Show)

-- | A field of type @Word#@.
data UWord (p :: Type) = UWord { uWord# :: Word# }
  deriving (Eq, Ord, Show)

-- | Tag for 'K1': a field.
data R

-- | Tag for 'M1': a datatype.
data D

-- | Tag for 'M1': a constructor.
data C

-- | Tag for 'M1': a field selector.
data S

-- | A field.
type Rec0 = K1 R

-- | A datatype's metadata.
type D1 = M1 D

-- | A constructor's metadata.
type C1 = M1 C

-- | A field's metadata.
type S1 = M1 S

-- | Base's type-level metadata kind; here only a name, see the module notes.
data Meta

-- | Base's type-level fixity; here only a name, see the module notes.
data FixityI

-- | A constructor's fixity.
data Fixity = Prefix | Infix Associativity Int
  deriving (Eq, Ord, Show)

-- | The precedence of a fixity.
prec :: Fixity -> Int
prec Prefix = 10
prec (Infix _ n) = n

-- | An operator's associativity.
data Associativity = LeftAssociative | RightAssociative | NotAssociative
  deriving (Eq, Ord, Show, Enum, Bounded)

-- | A field's declared unpackedness.
data SourceUnpackedness = NoSourceUnpackedness | SourceNoUnpack | SourceUnpack
  deriving (Eq, Ord, Show, Enum, Bounded)

-- | A field's declared strictness.
data SourceStrictness = NoSourceStrictness | SourceLazy | SourceStrict
  deriving (Eq, Ord, Show, Enum, Bounded)

-- | A field's strictness as compiled.
data DecidedStrictness = DecidedLazy | DecidedStrict | DecidedUnpack
  deriving (Eq, Ord, Show, Enum, Bounded)

-- | Metadata of a datatype.
class Datatype d where
  -- | The datatype's name.
  datatypeName :: t d (f :: Type -> Type) a -> [Char]
  -- | The module it is declared in.
  moduleName :: t d (f :: Type -> Type) a -> [Char]
  -- | The package it is declared in.
  packageName :: t d (f :: Type -> Type) a -> [Char]
  packageName _ = "main"
  -- | Whether it is a newtype.
  isNewtype :: t d (f :: Type -> Type) a -> Bool
  isNewtype _ = False

-- | Metadata of a constructor.
class Constructor c where
  -- | The constructor's name.
  conName :: t c (f :: Type -> Type) a -> [Char]
  -- | Its fixity.
  conFixity :: t c (f :: Type -> Type) a -> Fixity
  conFixity _ = Prefix
  -- | Whether it has record syntax.
  conIsRecord :: t c (f :: Type -> Type) a -> Bool
  conIsRecord _ = False

-- | Metadata of a field.
class Selector s where
  -- | The field's name, empty for a positional field.
  selName :: t s (f :: Type -> Type) a -> [Char]
  -- | Its declared unpackedness.
  selSourceUnpackedness :: t s (f :: Type -> Type) a -> SourceUnpackedness
  selSourceUnpackedness _ = NoSourceUnpackedness
  -- | Its declared strictness.
  selSourceStrictness :: t s (f :: Type -> Type) a -> SourceStrictness
  selSourceStrictness _ = NoSourceStrictness
  -- | Its strictness as compiled.
  selDecidedStrictness :: t s (f :: Type -> Type) a -> DecidedStrictness
  selDecidedStrictness _ = DecidedLazy

-- | Types with a generic representation. @deriving Generic@ gives 'Rep'
-- and 'from'/'to'.
class Generic a where
  -- | The representation.
  type Rep a :: Type -> Type
  -- | To the representation.
  from :: a -> Rep a x
  -- | From the representation.
  to :: Rep a x -> a

-- | Type constructors with a generic representation of their last
-- parameter.
class Generic1 (f :: Type -> Type) where
  -- | The representation.
  type Rep1 f :: Type -> Type
  -- | To the representation.
  from1 :: f a -> Rep1 f a
  -- | From the representation.
  to1 :: Rep1 f a -> f a

instance Functor U1 where
  fmap _ U1 = U1

instance Functor Par1 where
  fmap f (Par1 a) = Par1 (f a)

instance Functor f => Functor (Rec1 f) where
  fmap f (Rec1 a) = Rec1 (fmap f a)

instance Functor (K1 i c) where
  fmap _ (K1 c) = K1 c

instance Functor f => Functor (M1 i c f) where
  fmap f (M1 a) = M1 (fmap f a)

instance (Functor f, Functor g) => Functor (f :+: g) where
  fmap f (L1 a) = L1 (fmap f a)
  fmap f (R1 a) = R1 (fmap f a)

instance (Functor f, Functor g) => Functor (f :*: g) where
  fmap f (a :*: b) = fmap f a :*: fmap f b

instance (Functor f, Functor g) => Functor (f :.: g) where
  fmap f (Comp1 a) = Comp1 (fmap (fmap f) a)
