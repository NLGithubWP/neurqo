SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND ph.CreationDate>='2012-01-18 03:25:40'::timestamp AND ph.PostHistoryTypeId=2;
