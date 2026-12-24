SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND ph.CreationDate>='2012-12-07 06:08:01'::timestamp AND ph.PostHistoryTypeId=2;
