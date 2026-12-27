{-# LANGUAGE RankNTypes #-}
module A where
newtype NT f g = NT { runNT :: forall a. f a -> g a }
data DT f g = DT { runDT :: forall a. f a -> g a }
